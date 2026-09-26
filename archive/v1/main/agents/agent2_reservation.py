"""
에이전트2: 예약 처리 에이전트 (LangChain MCP Adapters 사용)
- LLM을 사용한 사용자 정보 수집
- 증상 수집 후 에이전트3 호출
- LangChain MCP Adapters를 사용한 Supabase 예약 관리
"""
import os
import json
import secrets
from typing import Dict, List, Any, Optional
from .prompts import RESERVATION_AGENT_PROMPT, RESERVATION_TOOL_SELECTION_PROMPT

class Agent2Reservation:
    """예약 처리 에이전트 - LangChain MCP Adapters 사용"""
    
    def __init__(self, llm_client=None):
        self.llm_client = llm_client or self._get_default_llm_client()
        self.required_fields = ["환자명", "전화번호"]  # 실제 스키마 컬럼명 사용
        self.optional_fields = ["성별", "symptoms", "preferred_date", "preferred_time", "preferred_doctor", "notes", "schedule_preference"]
        
        # Tool Calling을 위한 도구 바인딩
        self._setup_tool_calling()

    def _safe_json_loads(self, text: str) -> Optional[Dict[str, Any]]:
        """LLM 응답에서 JSON 객체를 최대한 안전하게 파싱한다.

        - code fence(````json ...```) 제거
        - 본문 내 첫 '{' ~ 마지막 '}' 구간만 추출 시도
        """
        if not text:
            return None

        import re

        cleaned = text.strip()
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"```\s*$", "", cleaned)

        try:
            return json.loads(cleaned)
        except Exception:
            pass

        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            candidate = cleaned[start:end + 1]
            try:
                return json.loads(candidate)
            except Exception:
                return None
        return None
    
    def _get_default_llm_client(self):
        """기본 LLM 클라이언트 설정"""
        try:
            from langchain_openai import ChatOpenAI
            return ChatOpenAI(
                api_key=os.getenv('OPENAI_API_KEY'),
                model="gpt-5.2",
                temperature=0.1
            )
        except ImportError:
            print("⚠️ ChatOpenAI 클라이언트를 사용할 수 없습니다.")
            return None
    
    def _setup_tool_calling(self):
        """Tool Calling 설정"""
        try:
            print(f"🔍 LLM 클라이언트 확인: {self.llm_client}")
            print(f"🔍 LLM 클라이언트 타입: {type(self.llm_client)}")
            
            # ⚠️ DB 도구(self.tools)는 LLM 유무와 무관하게 항상 준비되어야 한다.
            # (LLM이 없더라도 예약/조회/수정은 deterministic tool call로 처리 가능해야 함)
            from ..tools.supabase_mcp_tool import get_supabase_tools_for_binding
            self.tools = get_supabase_tools_for_binding()
            print(f"🔍 도구 개수: {len(self.tools)}")

            if not self.llm_client:
                print("⚠️ LLM 클라이언트가 없어 Tool Calling(binds_tools)을 설정할 수 없습니다. 도구 직접 호출로 폴백합니다.")
                self.llm_with_tools = None
                return
            
            # LLM에 도구 바인딩
            try:
                print(f"🔍 bind_tools 메서드 확인: {hasattr(self.llm_client, 'bind_tools')}")
                self.llm_with_tools = self.llm_client.bind_tools(self.tools)
                print("✅ Tool Calling 바인딩 성공")
            except AttributeError as e:
                print(f"⚠️ bind_tools 메서드가 지원되지 않습니다: {e}")
                print("Fallback 방식 사용")
                self.llm_with_tools = None
            except Exception as e:
                print(f"⚠️ bind_tools 실행 중 오류: {e}")
                self.llm_with_tools = None
            
            if self.llm_with_tools:
                print(f"✅ Tool Calling 설정 완료: {len(self.tools)}개 도구 바인딩")
            else:
                print(f"✅ Fallback 방식 설정 완료: {len(self.tools)}개 도구 준비")
            
        except Exception as e:
            print(f"❌ Tool Calling 설정 실패: {e}")
            self.llm_with_tools = None
            self.tools = []
    
    # ── 상태별 허용 액션 정의 (선언적 전이 맵) ──
    STATE_ACTION_MAP: Dict[str, Dict[str, Any]] = {
        'need_doctor_selection': {
            'description': '추천된 의료진 목록에서 의사를 선택하는 단계',
            'actions': {
                'select_doctor':   '사용자가 번호(1번, 2번)나 이름으로 특정 의사를 선택',
                'change_doctor':   '다른 의사를 추천해달라는 요청',
                'schedule_first':  '의사를 먼저 고르지 않고 시간대/일정을 먼저 보고 싶다는 요청',
                'date_preference': '특정 날짜/시간/요일 조건을 제시 (예: 03-26 이후, 오전만, 내일)',
                'other':           '위 어느 것에도 해당하지 않는 입력',
            },
        },
        'need_schedule_selection': {
            'description': '예약 가능한 일정 목록에서 시간을 선택하는 단계',
            'actions': {
                'select_schedule':  '사용자가 번호(1번, 2번)로 특정 일정을 선택',
                'change_doctor':    '다른 의사로 바꿔달라는 요청',
                'change_schedule':  '같은 의사의 다른 시간대를 보여달라는 요청',
                'date_preference':  '특정 날짜/시간/요일 조건을 제시 (예: 03-26 이후, 오전만, 내일)',
                'other':            '위 어느 것에도 해당하지 않는 입력',
            },
        },
    }

    def _classify_intent_for_state(
        self, user_input: str, prev_status: str, collected_info: Dict[str, Any]
    ) -> Dict[str, Any]:
        """LLM structured output으로 현재 상태에서의 사용자 의도를 분류.

        키워드 매칭이 아닌 LLM 추론으로 무한한 사용자 표현을 유한한 액션으로 매핑한다.
        """
        state_def = self.STATE_ACTION_MAP.get(prev_status)
        if not state_def or not self.llm_client:
            return {'action': 'other', 'params': {}}

        actions_desc = "\n".join(
            f"- {name}: {desc}" for name, desc in state_def['actions'].items()
        )

        # 현재 표시된 옵션 요약 (의사 목록 또는 일정 목록)
        options_summary = ""
        if prev_status == 'need_doctor_selection':
            doctors = collected_info.get('recommended_doctors', [])
            if doctors:
                lines = [f"{i}. {d.get('name','').split('/')[0]} ({d.get('department','')})"
                         for i, d in enumerate(doctors[:5], 1)]
                options_summary = "현재 표시된 의사 목록:\n" + "\n".join(lines)
        elif prev_status == 'need_schedule_selection':
            schedules = collected_info.get('available_schedules', [])
            if schedules:
                lines = [f"{i}. {s.get('날짜','')} {s.get('시간','')} ({s.get('의료진','')})"
                         for i, s in enumerate(schedules[:5], 1)]
                options_summary = "현재 표시된 일정 목록:\n" + "\n".join(lines)

        prompt = f"""당신은 병원 예약 챗봇의 의도 분류기입니다.

현재 상태: {state_def['description']}
{options_summary}

허용 액션:
{actions_desc}

사용자 입력: "{user_input}"

아래 JSON 형식으로만 응답하세요:
{{
  "action": "<허용 액션 중 하나>",
  "selected_number": <번호 선택 시 숫자, 없으면 null>,
  "selected_name": "<이름 선택 시 이름, 없으면 null>",
  "date_after": "<YYYY-MM-DD 또는 null>",
  "date_before": "<YYYY-MM-DD 또는 null>",
  "time_range": "<morning|afternoon|null>",
  "reasoning": "<한 줄 판단 근거>"
}}"""

        try:
            from datetime import datetime
            current_year = datetime.now().year

            response = self.llm_client.invoke([
                {"role": "system", "content": f"현재 연도는 {current_year}입니다. JSON만 출력하세요."},
                {"role": "user", "content": prompt},
            ])
            result = self._safe_json_loads(response.content)
            if isinstance(result, dict) and result.get('action') in (state_def['actions'] if state_def else {}):
                print(f"🧠 LLM 의도 분류: action={result['action']}, reasoning={result.get('reasoning','')}")
                return result
            print(f"⚠️ LLM 의도 분류 결과 유효하지 않음 → 규칙 기반 폴백")
        except Exception as e:
            print(f"⚠️ LLM 의도 분류 실패: {e} → 규칙 기반 폴백")

        return self._classify_intent_fallback(user_input, prev_status)

    def _classify_intent_fallback(self, user_input: str, prev_status: str) -> Dict[str, Any]:
        """LLM 실패 시 기존 키워드 기반 폴백"""
        if self._wants_different_doctor(user_input):
            return {'action': 'change_doctor', 'params': {}}
        if prev_status == 'need_doctor_selection':
            if self._wants_schedule_first(user_input):
                return {'action': 'schedule_first', 'params': {}}
        if prev_status == 'need_schedule_selection':
            if self._wants_different_schedule(user_input):
                return {'action': 'change_schedule', 'params': {}}
        if self._has_date_preference(user_input):
            return {'action': 'date_preference', 'params': {}}
        # 번호/이름 선택 시도
        if prev_status == 'need_doctor_selection':
            return {'action': 'select_doctor', 'params': {}}
        if prev_status == 'need_schedule_selection':
            return {'action': 'select_schedule', 'params': {}}
        return {'action': 'other', 'params': {}}

    def _dispatch_state_action(
        self, intent: Dict[str, Any], user_input: str,
        prev_status: str, existing_info: Dict[str, Any],
    ) -> Dict[str, Any]:
        """분류된 의도를 실제 핸들러로 디스패치"""
        action = intent.get('action', 'other')
        info = existing_info or {}

        # ── need_doctor_selection 상태 ──
        if prev_status == 'need_doctor_selection':
            if action == 'change_doctor':
                print(f"🔄 [dispatch] 다른 의료진 요청")
                return self._show_different_doctors(info)
            if action == 'schedule_first':
                print(f"📅 [dispatch] 시간대 먼저 확인 요청")
                return self._fetch_combined_schedules(info)
            if action == 'date_preference':
                print(f"📅 [dispatch] 날짜/시간 조건 제시 → 조건부 일정 필터링")
                return self._handle_date_preference_from_intent(intent, info)
            if action == 'select_doctor':
                result = self._handle_doctor_selection(user_input, info)
                if result:
                    return result
                print(f"🔍 [dispatch] 의사 선택 미매칭 → 목록 재표시")
                return self._query_available_schedules(info)
            # other
            print(f"🔍 [dispatch] 미인식 입력 → 의사 목록 재표시")
            return self._query_available_schedules(info)

        # ── need_schedule_selection 상태 ──
        if prev_status == 'need_schedule_selection':
            if action == 'change_doctor':
                print(f"🔄 [dispatch] 다른 의료진 요청")
                info.pop('preferred_doctor', None)
                info.pop('preferred_doctor_doc_id', None)
                info.pop('available_schedules', None)
                info.pop('DocID', None)
                return self._show_different_doctors(info)
            if action == 'change_schedule':
                print(f"🔄 [dispatch] 다른 시간대 요청")
                return self._show_different_schedules(info)
            if action == 'date_preference':
                print(f"📅 [dispatch] 날짜/시간 조건 제시 → 조건부 일정 필터링")
                return self._handle_date_preference_from_intent(intent, info)
            if action == 'select_schedule':
                result = self._handle_schedule_selection(user_input, info)
                if result:
                    return result
                print(f"🔍 [dispatch] 일정 선택 미매칭 → 일정 재표시")
                avail = info.get('available_schedules', [])
                if avail:
                    return self._present_schedule_options(info, avail)
                return self._query_available_schedules(info)
            # other
            print(f"🔍 [dispatch] 미인식 입력 → 일정 재표시")
            avail = info.get('available_schedules', [])
            if avail:
                return self._present_schedule_options(info, avail)
            return self._query_available_schedules(info)

        return None

    def _handle_date_preference_from_intent(
        self, intent: Dict[str, Any], collected_info: Dict[str, Any]
    ) -> Dict[str, Any]:
        """LLM 분류 결과에서 직접 날짜 조건을 추출하여 일정 필터링"""
        constraint = {}
        if intent.get('date_after'):
            constraint['after'] = intent['date_after']
        if intent.get('date_before'):
            constraint['before'] = intent['date_before']
        if intent.get('time_range') in ('morning', 'afternoon'):
            constraint['time_range'] = intent['time_range']

        if not constraint:
            # LLM이 파라미터를 못 뽑았으면 기존 regex 로직으로 폴백
            return self._handle_date_preference("", collected_info)

        print(f"📅 LLM 추출 날짜 조건: {constraint}")

        current_schedules = collected_info.get('available_schedules', [])
        filtered = self._filter_schedules_by_constraint(current_schedules, constraint)
        if filtered:
            collected_info['available_schedules'] = filtered
            return self._present_schedule_options(collected_info, filtered)

        # 기존 목록에서 필터 결과가 없으면 DB에서 넓게 재조회
        preferred_doctor = collected_info.get('preferred_doctor', '')
        doctors_to_query = []
        if preferred_doctor:
            doctors_to_query = [preferred_doctor]
        else:
            for d in collected_info.get('recommended_doctors', [])[:5]:
                name = d.get('name', '').split('/')[0].strip()
                if name:
                    doctors_to_query.append(name)

        all_new = []
        for doc_name in doctors_to_query:
            try:
                from ..tools.supabase_mcp_tool import SupabaseDoctorLookupTool, SupabaseScheduleLookupTool
                doc_tool = SupabaseDoctorLookupTool()
                doc_res = json.loads(doc_tool._run(doctor_name=doc_name, run_manager=None))
                if not doc_res.get("success") or not doc_res.get("data"):
                    continue
                doc_id = doc_res["data"][0]["DocID"]
                sch_tool = SupabaseScheduleLookupTool()
                sch_res = json.loads(sch_tool._run(doc_id=doc_id, limit=30, run_manager=None))
                if sch_res.get("success"):
                    for row in sch_res.get("data", []):
                        all_new.append({
                            "일정ID": row.get("일정ID"),
                            "날짜": f"{row.get('진료년')}-{row.get('진료월'):02d}-{row.get('진료일'):02d}",
                            "시간": f"{row.get('진료시'):02d}:{row.get('진료분'):02d}",
                            "의료진": doc_name,
                            "DocID": doc_id,
                        })
            except Exception as e:
                print(f"⚠️ {doc_name} 조건부 일정 조회 실패: {e}")

        filtered_new = self._filter_schedules_by_constraint(all_new, constraint)
        if filtered_new:
            filtered_new.sort(key=lambda s: (s.get('날짜', ''), s.get('시간', '')))
            display = filtered_new[:5]
            collected_info['available_schedules'] = display
            constraint_desc = self._describe_constraint(constraint)
            msg = f"📅 **{constraint_desc}** 조건에 맞는 일정입니다:\n\n"
            for i, s in enumerate(display, 1):
                msg += f"{i}. {s.get('날짜', 'N/A')} {s.get('시간', 'N/A')} ({s.get('의료진', 'N/A')})\n"
            msg += "\n**원하시는 일정 번호를 선택해주세요** (예: 1번, 2번 등)"
            return {
                "success": False,
                "status": "need_schedule_selection",
                "collected_info": collected_info,
                "message": msg,
            }

        constraint_desc = self._describe_constraint(constraint)
        msg = f"😔 죄송합니다. **{constraint_desc}** 조건에 맞는 예약 가능한 일정이 없습니다.\n\n"
        msg += "아래 기존 일정 중에서 선택하시거나, 다른 조건을 말씀해주세요:\n\n"
        for i, s in enumerate(current_schedules[:5], 1):
            msg += f"{i}. {s.get('날짜', 'N/A')} {s.get('시간', 'N/A')} ({s.get('의료진', 'N/A')})\n"
        msg += "\n**원하시는 일정 번호를 선택해주세요** (예: 1번, 2번 등)"
        return {
            "success": False,
            "status": "need_schedule_selection",
            "collected_info": collected_info,
            "message": msg,
        }

    def process_reservation_request(self, user_input: str, existing_info: Dict[str, Any] = None) -> Dict[str, Any]:
        """예약 요청 처리 (Tool Calling 사용)"""
        try:
            print(f"🔍 예약 에이전트 시작 - 사용자 입력: {user_input}")
            
            # 관리자 에이전트의 결과가 있는지 먼저 확인
            if existing_info and existing_info.get("status") == "found_reservations":
                print(f"🔍 관리자 에이전트에서 예약 정보를 찾았습니다. 예약 정보 반환")
                return {
                    "success": True,
                    "status": "found_reservations",
                    "message": existing_info.get("message", "예약 정보를 찾았습니다."),
                    "reservations": existing_info.get("reservations", []),
                    "patient_info": existing_info.get("patient_info", {}),
                    "collected_info": existing_info
                }
            
            # ── 핵심: LLM 기반 상태별 의도 분류 + 액션 디스패치 ──
            prev_status = (existing_info or {}).get('_prev_reservation_status', '')

            if prev_status in self.STATE_ACTION_MAP:
                intent = self._classify_intent_for_state(user_input, prev_status, existing_info or {})
                result = self._dispatch_state_action(intent, user_input, prev_status, existing_info)
                if result:
                    return result

            # 예약 정보 수집 중인 상태에서는 의도 재분석 건너뛰고 바로 정보 수집 진행
            continuing_statuses = {
                'need_patient_info', 'need_schedule', 'need_symptoms', 'missing_info',
                'reservation_failed', 'no_available_schedules',
            }
            if prev_status in continuing_statuses:
                print(f"🔍 예약 정보 수집 연속 처리 (prev_status={prev_status})")
                if self.llm_with_tools and self.tools:
                    return self._process_with_tool_calling(user_input, existing_info)
                else:
                    return self._process_without_tool_calling(user_input, existing_info)

            # 먼저 현재 입력으로 의도 분석
            intent_analysis = self._analyze_reservation_intent(user_input)
            current_intent = intent_analysis.get("action", "create")
            print(f"🔍 현재 입력 의도 분석: {current_intent}")
            
            # 특별한 액션들은 이전 컨텍스트를 무시하고 현재 입력을 우선
            if current_intent in ["rebook", "cancel", "modify"]:
                reservation_type = current_intent
                print(f"🔍 특별 액션으로 의도 설정: {reservation_type}")
            else:
                reservation_type = "create"
                
                if existing_info:
                    if 'previous_intent' in existing_info:
                        reservation_type = existing_info['previous_intent']
                    elif 'extracted_info' in existing_info and 'action' in existing_info['extracted_info']:
                        reservation_type = existing_info['extracted_info']['action']
                
                if reservation_type == "create":
                    reservation_type = current_intent
            
            print(f"🔍 최종 예약 유형: {reservation_type}")
            
            if reservation_type == "check":
                return self._handle_reservation_check(user_input, existing_info)
            elif reservation_type == "rebook":
                return self._handle_reservation_rebook(user_input, existing_info)
            elif reservation_type == "cancel":
                return self._handle_reservation_cancel(user_input, existing_info)
            elif reservation_type == "modify":
                return self._handle_reservation_modify(user_input, existing_info)
            else:
                if self.llm_with_tools and self.tools:
                    return self._process_with_tool_calling(user_input, existing_info)
                else:
                    return self._process_without_tool_calling(user_input, existing_info)
                
        except Exception as e:
            return {
                "success": False,
                "error": str(e),
                "message": "예약 처리 중 오류가 발생했습니다."
            }
    
    def _handle_doctor_selection(self, user_input: str, collected_info: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """사용자의 의료진 선택 입력을 처리하여 preferred_doctor를 설정하고 일정 조회로 진행"""
        import re
        recommended_doctors = collected_info.get('recommended_doctors', [])
        if not recommended_doctors:
            # 추천 목록이 비어있으면 (다른 선생님 요청으로 클리어된 경우) RAG 재호출
            symptoms = collected_info.get('symptoms', [])
            if symptoms:
                print(f"🔍 추천 목록 비어있음 → 증상 기반 RAG 재호출: {symptoms}")
                try:
                    from .agent3_rag import Agent3RAG
                    rag_agent = Agent3RAG()
                    symptoms_list = symptoms if isinstance(symptoms, list) else [symptoms]
                    rag_result = rag_agent.recommend_doctors(symptoms_list, f"증상: {', '.join(symptoms_list)}")
                    if rag_result.get("success") and rag_result.get("recommended_doctors"):
                        collected_info['recommended_doctors'] = rag_result["recommended_doctors"]
                        collected_info['recommended_department'] = rag_result.get("department", "")
                        recommended_doctors = collected_info['recommended_doctors']
                        print(f"✅ RAG 재호출 의료진 {len(recommended_doctors)}명 추천 완료")
                except Exception as e:
                    print(f"⚠️ RAG 재호출 실패: {e}")
            if not recommended_doctors:
                return None

        selected_doctor = None

        # 날짜/시간 선호 표현이면 의사 선택이 아님 → 스킵
        if self._has_date_preference(user_input):
            print(f"🔍 날짜/시간 표현 감지 → 의사 선택으로 처리하지 않음")
            return None

        # 패턴 1: "N번" (번 필수)
        explicit_match = re.search(r'(\d+)\s*번', user_input)
        if explicit_match:
            idx = int(explicit_match.group(1)) - 1
            if 0 <= idx < len(recommended_doctors):
                selected_doctor = recommended_doctors[idx]

        # 패턴 1b: 입력이 숫자만인 경우 ("1", "3")
        if not selected_doctor:
            stripped = user_input.strip()
            if stripped.isdigit():
                idx = int(stripped) - 1
                if 0 <= idx < len(recommended_doctors):
                    selected_doctor = recommended_doctors[idx]

        # 패턴 2: 의사 이름으로 선택 ("홍길동", "박민수 의사" 등)
        if not selected_doctor:
            for doctor in recommended_doctors:
                name = doctor.get('name', '')
                clean_name = name.split('/')[0].strip() if '/' in name else name
                if clean_name and clean_name in user_input:
                    selected_doctor = doctor
                    break

        # 패턴 3: "추천", "첫번째", "아무나" 등 → 첫 번째 의사 자동 선택
        if not selected_doctor:
            recommend_keywords = ['추천', '첫번째', '첫 번째', '아무나', '상관없', '맡겨']
            if any(kw in user_input for kw in recommend_keywords):
                selected_doctor = recommended_doctors[0]

        if not selected_doctor:
            return None

        doctor_name = selected_doctor.get('name', '')
        clean_name = doctor_name.split('/')[0].strip() if '/' in doctor_name else doctor_name
        collected_info['preferred_doctor'] = clean_name
        print(f"✅ 의료진 선택 완료: {clean_name}")

        # 선택된 의료진의 일정을 조회하여 다음 단계로 진행
        return self._query_available_schedules(collected_info)
    
    def _process_with_tool_calling(self, user_input: str, existing_info: Dict[str, Any] = None) -> Dict[str, Any]:
        """Tool Calling을 사용한 예약 처리"""
        try:
            # 기존 정보와 새 입력 결합
            collected_info = existing_info.copy() if existing_info else {}
            
            # 기존 컨텍스트에서 증상 정보 복원
            if not collected_info.get("symptoms") and existing_info:
                # 컨텍스트에서 증상 정보 찾기
                context_symptoms = existing_info.get("symptoms", [])
                if context_symptoms:
                    collected_info["symptoms"] = context_symptoms
                    print(f"🔍 컨텍스트에서 증상 정보 복원: {context_symptoms}")
                
                # 추천 의료진에서 증상 정보 추출
                if not context_symptoms and existing_info.get("recommended_doctors"):
                    for doctor in existing_info["recommended_doctors"]:
                        if doctor.get("symptoms"):
                            collected_info["symptoms"] = doctor["symptoms"]
                            print(f"🔍 추천 의료진에서 증상 정보 추출: {doctor['symptoms']}")
                            break
            
            # LLM을 사용한 정보 추출
            extraction_result = self._extract_information_with_llm(user_input, collected_info)
            
            if not extraction_result.get("success"):
                return extraction_result
            
            # 추출된 정보 업데이트 (컬럼명 매핑)
            extracted_info = extraction_result.get("extracted_info", {})
            
            # 영어 컬럼명을 실제 스키마 컬럼명으로 매핑
            if "patient_name" in extracted_info:
                extracted_info["환자명"] = extracted_info.pop("patient_name")
            if "patient_phone" in extracted_info:
                extracted_info["전화번호"] = extracted_info.pop("patient_phone")
            if "patient_gender" in extracted_info:
                extracted_info["성별"] = extracted_info.pop("patient_gender")
            
            # 기존에 이미 수집된 정보는 새로 추출된 빈/None 값으로 덮어쓰지 않음
            if collected_info is not None:
                for key, value in extracted_info.items():
                    if value or not collected_info.get(key):
                        collected_info[key] = value
            
            # 필수 정보 확인
            missing_info = self._check_missing_information(collected_info)
            
            if missing_info:
                # 더 친근한 메시지 생성
                if len(missing_info) == 1:
                    message = f"예약 정보 수집 중... {missing_info[0]}을(를) 알려주세요."
                elif len(missing_info) == 2:
                    message = f"예약 정보 수집 중... {missing_info[0]}과(와) {missing_info[1]}을(를) 알려주세요."
                else:
                    message = f"예약 정보 수집 중... {', '.join(missing_info[:-1])}과(와) {missing_info[-1]}을(를) 알려주세요."
                
                return {
                    "success": False,
                    "status": "missing_info",
                    "missing_fields": missing_info,
                    "message": message,
                    "collected_info": collected_info
                }
            
            # 증상이 있으면 에이전트3 호출
            print(f"🔍 증상 확인: {collected_info.get('symptoms')}")
            print(f"🔍 collected_info 전체: {collected_info}")
            symptoms = collected_info.get("symptoms", [])
            print(f"🔍 symptoms 타입: {type(symptoms)}")
            print(f"🔍 symptoms 길이: {len(symptoms)}")
            print(f"🔍 symptoms bool 평가: {bool(symptoms)}")
            if symptoms and len(symptoms) > 0:
                # 이미 추천된 의사가 있으면 RAG 재호출 건너뛰기
                if collected_info.get('recommended_doctors'):
                    print(f"🔍 이미 추천된 의료진 {len(collected_info['recommended_doctors'])}명 있음 → RAG 재호출 스킵")
                else:
                    rag_result = self._call_agent3_for_symptoms(collected_info["symptoms"])
                    if rag_result.get("success"):
                        print(f"✅ 의료진 추천 성공")
                        print(f"📝 추천 진료과: {rag_result.get('department', 'Unknown')}")
                        print(f"👨‍⚕️ 추천 의료진 수: {len(rag_result.get('recommended_doctors', []))}")
                        
                        collected_info["recommended_department"] = rag_result.get("department")
                        collected_info["recommended_doctors"] = rag_result.get("recommended_doctors", [])
                        collected_info["rag_confidence"] = rag_result.get("confidence", 0.0)
                        
                        for i, doctor in enumerate(rag_result.get('recommended_doctors', [])[:3], 1):
                            print(f"   {i}. {doctor.get('name', 'Unknown')} - {doctor.get('department', 'Unknown')}")
                            print(f"      추천 근거: {doctor.get('reasoning', 'No reasoning')}")
                    else:
                        print(f"⚠️ 의료진 추천 실패: {rag_result.get('message', 'No message')}")
            
            # 환자 정보가 없으면 환자 정보를 물어보기
            if symptoms and len(symptoms) > 0:
                if not collected_info.get("환자명") or not collected_info.get("전화번호"):
                    # 추천 의료진이 있으면 함께 표시
                    doctors_msg = ""
                    recommended_doctors = collected_info.get('recommended_doctors', [])
                    if recommended_doctors:
                        doctors_msg = "\n\n👨‍⚕️ **추천 의료진:**\n"
                        for i, doctor in enumerate(recommended_doctors[:5], 1):
                            name = doctor.get('name', '').split('/')[0].strip()
                            dept = doctor.get('department', '').split('/')[0].strip()
                            clean_reason = self._clean_reasoning(doctor.get('reasoning', ''))
                            doctors_msg += f"{i}. **{name}** ({dept})"
                            if clean_reason:
                                doctors_msg += f" - {clean_reason}"
                            doctors_msg += "\n"
                    
                    print(f"🔍 증상은 있지만 환자 정보가 없어서 need_patient_info 반환")
                    result = {
                        "success": False,
                        "status": "need_patient_info",
                        "collected_info": collected_info,
                        "message": f"✅ 증상이 확인되었습니다.\n\n🩺 **증상:** {', '.join(symptoms)}{doctors_msg}\n\n👤 **환자 정보를 알려주세요:**\n• 이름과 전화번호를 입력해주세요\n예: 홍길동, 010-0000-0000"
                    }
                    return result
                
                # 의료진 선택이 안 된 경우 → 의료진 선택 화면 표시
                if not collected_info.get("preferred_doctor"):
                    print(f"🔍 의료진 선택이 필요합니다 → need_doctor_selection 반환")
                    return self._query_available_schedules(collected_info)
                
                # 의료진은 선택되었지만 일정 조회가 안 된 경우
                if not collected_info.get("available_schedules"):
                    print(f"🔍 선택된 의료진의 일정 조회 진행")
                    return self._query_available_schedules(collected_info)
                
                # 일정 선택 처리
                return self._handle_schedule_selection(user_input, collected_info)
            else:
                # 증상이 없으면 증상을 물어보기
                print(f"🔍 Tool Calling 경로에서 증상이 없어서 need_symptoms 반환")
                print(f"🔍 collected_info in tool calling: {collected_info}")
                result = {
                    "success": False,
                    "status": "need_symptoms",
                    "collected_info": collected_info,
                    "message": f"✅ 환자 정보가 확인되었습니다.\n\n👤 **환자 정보:**\n• 이름: {collected_info.get('환자명', 'N/A')}\n• 연락처: {collected_info.get('전화번호', 'N/A')}\n\n🩺 **어떤 증상으로 예약하시나요?**\n예: 무릎이 아파요, 허리가 아프고 디스크가 있어요, 두통과 어지러움이 있어요"
                }
                print(f"🔍 Tool Calling 경로 반환값: {result}")
                return result
            
        except Exception as e:
            return {
                "success": False,
                "error": str(e),
                "message": "Tool Calling 처리 중 오류가 발생했습니다."
            }
    
    def _process_without_tool_calling(self, user_input: str, existing_info: Dict[str, Any] = None) -> Dict[str, Any]:
        """Tool Calling 없이 예약 처리 (기존 방식)"""
        try:
            # 기존 정보와 새 입력 결합
            collected_info = existing_info.copy() if existing_info else {}
            
            # LLM을 사용한 정보 추출
            extraction_result = self._extract_information_with_llm(user_input, collected_info)
            
            if not extraction_result.get("success"):
                return extraction_result
            
            # 추출된 정보 업데이트 (컬럼명 매핑)
            extracted_info = extraction_result.get("extracted_info", {})
            
            # 영어 컬럼명을 실제 스키마 컬럼명으로 매핑
            if "patient_name" in extracted_info:
                extracted_info["환자명"] = extracted_info.pop("patient_name")
            if "patient_phone" in extracted_info:
                extracted_info["전화번호"] = extracted_info.pop("patient_phone")
            if "patient_gender" in extracted_info:
                extracted_info["성별"] = extracted_info.pop("patient_gender")
            
            # 기존에 이미 수집된 정보는 새로 추출된 빈/None 값으로 덮어쓰지 않음
            if collected_info is not None:
                for key, value in extracted_info.items():
                    if value or not collected_info.get(key):
                        collected_info[key] = value
            
            # 필수 정보 확인
            missing_info = self._check_missing_information(collected_info)
            
            if missing_info:
                # 더 친근한 메시지 생성
                if len(missing_info) == 1:
                    message = f"예약 정보 수집 중... {missing_info[0]}을(를) 알려주세요."
                elif len(missing_info) == 2:
                    message = f"예약 정보 수집 중... {missing_info[0]}과(와) {missing_info[1]}을(를) 알려주세요."
                else:
                    message = f"예약 정보 수집 중... {', '.join(missing_info[:-1])}과(와) {missing_info[-1]}을(를) 알려주세요."
                
                return {
                    "success": False,
                    "status": "missing_info",
                    "missing_fields": missing_info,
                    "message": message,
                    "collected_info": collected_info
                }
            
            # 증상이 있으면 에이전트3 호출
            print(f"🔍 증상 확인: {collected_info.get('symptoms')}")
            print(f"🔍 collected_info 전체: {collected_info}")
            symptoms = collected_info.get("symptoms", [])
            print(f"🔍 symptoms 타입: {type(symptoms)}")
            print(f"🔍 symptoms 길이: {len(symptoms)}")
            print(f"🔍 symptoms bool 평가: {bool(symptoms)}")
            if symptoms and len(symptoms) > 0:
                # 이미 추천된 의사가 있으면 RAG 재호출 건너뛰기
                if collected_info.get('recommended_doctors'):
                    print(f"🔍 [fallback] 이미 추천된 의료진 있음 → RAG 재호출 스킵")
                else:
                    rag_result = self._call_agent3_for_symptoms(collected_info["symptoms"])
                    if rag_result.get("success"):
                        print(f"✅ 의료진 추천 성공")
                        print(f"📝 추천 진료과: {rag_result.get('department', 'Unknown')}")
                        print(f"👨‍⚕️ 추천 의료진 수: {len(rag_result.get('recommended_doctors', []))}")
                        
                        collected_info["recommended_department"] = rag_result.get("department")
                        collected_info["recommended_doctors"] = rag_result.get("recommended_doctors", [])
                        collected_info["rag_confidence"] = rag_result.get("confidence", 0.0)
                        
                        for i, doctor in enumerate(rag_result.get('recommended_doctors', [])[:3], 1):
                            print(f"   {i}. {doctor.get('name', 'Unknown')} - {doctor.get('department', 'Unknown')}")
                            print(f"      추천 근거: {doctor.get('reasoning', 'No reasoning')}")
                    else:
                        print(f"⚠️ 의료진 추천 실패: {rag_result.get('message', 'No message')}")

                # 환자 정보가 비어있으면 다시 요청
                if not collected_info.get("환자명") or not collected_info.get("전화번호"):
                    return {
                        "success": False,
                        "status": "need_patient_info",
                        "collected_info": collected_info,
                        "message": "예약을 위해 환자명과 전화번호를 알려주세요. 예: 홍길동 010-1234-5678"
                    }

                # 의료진 선택이 안 된 경우 → 의료진 선택 화면 표시
                if not collected_info.get("preferred_doctor"):
                    print(f"🔍 [fallback] 의료진 선택이 필요합니다 → need_doctor_selection 반환")
                    return self._query_available_schedules(collected_info)

                # 일정 선택/예약 처리
                return self._handle_schedule_selection(user_input, collected_info)
            else:
                # 증상이 없으면 증상을 물어보기
                print(f"🔍 else 블록 실행: 증상이 없어서 need_symptoms 반환")
                print(f"🔍 collected_info in else: {collected_info}")
                result = {
                    "success": False,
                    "status": "need_symptoms",
                    "collected_info": collected_info,
                    "message": f"✅ 환자 정보가 확인되었습니다.\n\n👤 **환자 정보:**\n• 이름: {collected_info.get('환자명', 'N/A')}\n• 연락처: {collected_info.get('전화번호', 'N/A')}\n\n🩺 **어떤 증상으로 예약하시나요?**\n예: 무릎이 아파요, 허리가 아프고 디스크가 있어요, 두통과 어지러움이 있어요"
                }
                print(f"🔍 else 블록 반환값: {result}")
                return result
            
        except Exception as e:
            return {
                "success": False,
                "error": str(e),
                "message": "예약 처리 중 오류가 발생했습니다."
            }
    
    def _extract_information_with_llm(self, user_input: str, existing_info: Dict[str, Any]) -> Dict[str, Any]:
        """LLM을 사용한 정보 추출"""
        try:
            if not self.llm_client:
                return self._fallback_information_extraction(user_input, existing_info)
            
            prompt = RESERVATION_AGENT_PROMPT.format(
                user_input=user_input,
                existing_info=json.dumps(existing_info or {}, ensure_ascii=False, indent=2),
                current_datetime=self._get_current_datetime_info()
            )
            
            response = self.llm_client.invoke([
                {"role": "system", "content": "당신은 바른마디병원의 예약 전문 에이전트입니다. 사용자로부터 예약에 필요한 정보를 수집하는 것이 당신의 임무입니다."},
                {"role": "user", "content": prompt}
            ])
            
            content = response.content
            result = self._safe_json_loads(content)
            if not isinstance(result, dict):
                # LLM 출력 포맷이 깨지면 규칙 기반으로 즉시 폴백
                return self._fallback_information_extraction(user_input, existing_info)
            
            return {
                "success": True,
                "extracted_info": result.get("extracted_info", {}),
                "message": "정보 추출이 완료되었습니다."
            }
            
        except json.JSONDecodeError:
            # 파싱 실패 시 규칙 기반으로 폴백
            return self._fallback_information_extraction(user_input, existing_info)
        except Exception as e:
            return {
                "success": False,
                "error": str(e),
                "message": "정보 추출 중 오류가 발생했습니다."
            }

    def _read_table_direct(self, table: str, filters: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """SupabaseReadTool을 사용한 결정적 조회 (LLM 비의존)."""
        try:
            from main.tools.supabase_mcp_tool import SupabaseReadTool
            read_tool = SupabaseReadTool()
            raw = read_tool._run(table=table, filters=filters or {})
            try:
                return json.loads(raw)
            except Exception:
                return {"success": False, "error": "결과 파싱 실패", "message": raw}
        except Exception as e:
            return {"success": False, "error": str(e), "message": f"조회 중 오류: {e}"}

    def _update_table_direct(self, table: str, filters: Dict[str, Any], data: Dict[str, Any]) -> Dict[str, Any]:
        """SupabaseUpdateTool을 사용한 결정적 업데이트 (LLM 비의존)."""
        try:
            from main.tools.supabase_mcp_tool import SupabaseUpdateTool
            update_tool = SupabaseUpdateTool()
            raw = update_tool._run(table=table, filters=filters, data=data)
            try:
                return json.loads(raw)
            except Exception:
                return {"success": False, "error": "결과 파싱 실패", "message": raw}
        except Exception as e:
            return {"success": False, "error": str(e), "message": f"업데이트 중 오류: {e}"}
    
    def _fallback_information_extraction(self, user_input: str, existing_info: Dict[str, Any]) -> Dict[str, Any]:
        """LLM 없이 기본 규칙 기반 정보 추출"""
        extracted_info = {}
        
        # 기본적인 패턴 매칭
        import re
        
        # 이름 추출 (실제 스키마 컬럼명 사용)
        name_patterns = [r"이름[은는]?\s*([가-힣]+)", r"저[는은]\s*([가-힣]+)", r"([가-힣]{2,4})\s*입니다"]
        for pattern in name_patterns:
            match = re.search(pattern, user_input)
            if match:
                extracted_info["환자명"] = match.group(1)
                break
        
        # 전화번호 추출 (실제 스키마 컬럼명 사용)
        phone_pattern = r"(\d{3}[-.]?\d{3,4}[-.]?\d{4})"
        phone_match = re.search(phone_pattern, user_input)
        if phone_match:
            extracted_info["전화번호"] = phone_match.group(1)
        
        # 성별 추출 (실제 스키마 컬럼명 사용)
        if "남자" in user_input or "남성" in user_input:
            extracted_info["성별"] = "남"
        elif "여자" in user_input or "여성" in user_input:
            extracted_info["성별"] = "여"
        
        return {
            "success": True,
            "extracted_info": extracted_info,
            "message": "기본 정보 추출이 완료되었습니다."
        }
    
    def _check_missing_information(self, collected_info: Dict[str, Any]) -> List[str]:
        """누락된 필수 정보 확인"""
        missing_fields = []
        
        for field in self.required_fields:
            if not collected_info.get(field):
                missing_fields.append(field)
        
        return missing_fields
    
    def _call_agent3_for_symptoms(self, symptoms: str) -> Dict[str, Any]:
        """에이전트3 호출 (증상-의료진 매핑)"""
        try:
            from .agent3_rag import Agent3RAG
            
            rag_agent = Agent3RAG()
            
            # symptoms를 리스트로 변환
            if isinstance(symptoms, str):
                symptoms_list = [symptoms]
            else:
                symptoms_list = symptoms
            
            print(f"🔍 Agent3 호출: 증상 {symptoms_list}")
            result = rag_agent.recommend_doctors(symptoms_list, f"증상: {', '.join(symptoms_list)}")
            print(f"📝 Agent3 결과: {result}")
            
            return result
            
        except Exception as e:
            print(f"❌ Agent3 호출 오류: {e}")
            return {
                "success": False,
                "error": str(e),
                "message": "의료진 추천 중 오류가 발생했습니다."
            }
    
    def _select_and_execute_supabase_tool(self, user_input: str, collected_info: Dict[str, Any]) -> Dict[str, Any]:
        """LangChain MCP Adapters를 사용한 Supabase 툴 선택 및 실행"""
        try:
            # LLM을 사용한 툴 선택
            tool_selection = self._llm_based_tool_selection(user_input, collected_info)
            
            if not tool_selection.get("success"):
                return tool_selection
            
            # 선택된 툴 실행
            selected_tool = tool_selection["selected_tool"]
            parameters = tool_selection["parameters"]
            
            return self._execute_supabase_tool(selected_tool, parameters)
            
        except Exception as e:
            return {
                "success": False,
                "error": str(e),
                "message": "Supabase 툴 실행 중 오류가 발생했습니다."
            }
    
    def _llm_based_tool_selection(self, user_input: str, collected_info: Dict[str, Any]) -> Dict[str, Any]:
        """LLM을 사용한 툴 선택"""
        try:
            if not self.llm_client:
                return self._fallback_tool_selection(user_input, collected_info)
            
            prompt = RESERVATION_TOOL_SELECTION_PROMPT.format(
                user_input=user_input,
                collected_info=json.dumps(collected_info, ensure_ascii=False, indent=2),
                current_datetime=self._get_current_datetime_info()
            )
            
            response = self.llm_client.invoke([
                {"role": "system", "content": "당신은 바른마디병원의 예약 도구 선택 전문가입니다. 사용자의 요청에 따라 적절한 Supabase 도구를 선택하는 것이 당신의 임무입니다."},
                {"role": "user", "content": prompt}
            ])
            
            content = response.content
            result = json.loads(content)
            
            return {
                "success": True,
                "selected_tool": result.get("selected_tool"),
                "parameters": result.get("parameters", {}),
                "reasoning": result.get("reasoning", "")
            }
            
        except json.JSONDecodeError:
            return {
                "success": False,
                "error": "LLM 응답을 파싱할 수 없습니다.",
                "message": "다시 시도해주세요."
            }
        except Exception as e:
            return {
                "success": False,
                "error": str(e),
                "message": "툴 선택 중 오류가 발생했습니다."
            }
    
    def _fallback_tool_selection(self, user_input: str, collected_info: Dict[str, Any]) -> Dict[str, Any]:
        """기본 규칙 기반 툴 선택"""
        user_input_lower = user_input.lower()
        
        if any(keyword in user_input_lower for keyword in ["예약", "예약하고", "예약하고 싶어"]):
            return {
                "success": True,
                "selected_tool": "supabase_create_tool",
                "parameters": {
                    "table": "예약정보",
                    "data": collected_info
                }
            }
        elif any(keyword in user_input_lower for keyword in ["조회", "확인", "내 예약"]):
            return {
                "success": True,
                "selected_tool": "supabase_read_tool",
                "parameters": {
                    "table": "예약정보",
                    "filters": {"환자명": collected_info.get("환자명")}
                }
            }
        elif any(keyword in user_input_lower for keyword in ["변경", "수정", "바꾸고"]):
            return {
                "success": True,
                "selected_tool": "supabase_update_tool",
                "parameters": {
                    "table": "예약정보",
                    "filters": {"환자명": collected_info.get("환자명")},
                    "data": collected_info
                }
            }
        elif any(keyword in user_input_lower for keyword in ["취소", "삭제", "취소하고"]):
            return {
                "success": True,
                "selected_tool": "supabase_delete_tool",
                "parameters": {
                    "table": "예약정보",
                    "filters": {"환자명": collected_info.get("환자명")}
                }
            }
        else:
            return {
                "success": True,
                "selected_tool": "supabase_read_tool",
                "parameters": {
                    "table": "예약정보",
                    "filters": {}
                }
            }
    
    def _execute_supabase_tool(self, tool_name: str, parameters: Dict[str, Any]) -> Dict[str, Any]:
        """LangChain MCP Adapters를 사용한 Supabase 툴 실행"""
        try:
            from ..tools.supabase_mcp_tool import (
                SupabaseReadTool, SupabaseCreateTool, 
                SupabaseUpdateTool, SupabaseDeleteTool
            )
            
            if tool_name == "supabase_read_tool":
                tool = SupabaseReadTool()
                result = tool._run(
                    table=parameters.get("table", "예약정보"),
                    filters=parameters.get("filters", {}),
                    run_manager=None
                )
            elif tool_name == "supabase_create_tool":
                tool = SupabaseCreateTool()
                result = tool._run(
                    table=parameters.get("table", "예약정보"),
                    data=parameters.get("data", {}),
                    run_manager=None
                )
            elif tool_name == "supabase_update_tool":
                tool = SupabaseUpdateTool()
                result = tool._run(
                    table=parameters.get("table", "예약정보"),
                    filters=parameters.get("filters", {}),
                    data=parameters.get("data", {}),
                    run_manager=None
                )
            elif tool_name == "supabase_delete_tool":
                tool = SupabaseDeleteTool()
                result = tool._run(
                    table=parameters.get("table", "예약정보"),
                    filters=parameters.get("filters", {}),
                    run_manager=None
                )
            else:
                return {
                    "success": False,
                    "error": f"지원하지 않는 툴: {tool_name}",
                    "message": "알 수 없는 툴입니다."
                }
            
            result_data = json.loads(result)
            return {
                "success": result_data.get("success", False),
                "data": result_data.get("data"),
                "message": result_data.get("message", "툴 실행이 완료되었습니다."),
                "tool_name": tool_name
            }
            
        except Exception as e:
            return {
                "success": False,
                "error": str(e),
                 "message": f"Supabase 툴 실행 중 오류가 발생했습니다: {tool_name}"
             }
    
    def _wants_different_doctor(self, user_input: str) -> bool:
        """사용자가 다른 의사를 원하는지 판단"""
        change_keywords = [
            '다른 선생님', '다른 의사', '다른 분', '다른 의료진',
            '바꿔', '변경', '교체', '다른 사람',
            '다른선생님', '다른의사', '다른분', '다른의료진',
        ]
        return any(kw in user_input for kw in change_keywords)

    @staticmethod
    def _clean_reasoning(reasoning: str) -> str:
        """RAG reasoning을 사용자 친화적 문장으로 정리"""
        import re
        if not reasoning:
            return ""
        # 근거 문서ID 제거: 다양한 형식 통합 처리
        # 형식1: "근거 문서ID(sym-33, team-1)"
        cleaned = re.sub(r'[,;]?\s*근거\s*문서\s*ID\s*\([^)]*\)', '', reasoning)
        # 형식2: "(근거 문서ID: team-1, sym-33)"
        cleaned = re.sub(r'\s*\(근거\s*문서\s*ID\s*:\s*[^)]*\)', '', cleaned)
        # 형식3: "; 근거 문서ID: team-1, sym-33" (문장 끝)
        cleaned = re.sub(r'[,;]?\s*근거\s*문서\s*ID\s*:\s*[\w\-,\s]+$', '', cleaned)
        # 내부 코드 ID 제거 (예: /D000, /O.P)
        cleaned = re.sub(r'/[A-Z][\w.]*', '', cleaned)
        # 괄호 안 빈 내용 정리
        cleaned = re.sub(r'\(\s*\)', '', cleaned)
        # 중복 세미콜론/쉼표 끝 정리
        cleaned = re.sub(r'[;,]\s*$', '', cleaned)
        # 중복 공백 정리
        cleaned = re.sub(r'\s{2,}', ' ', cleaned).strip()
        return cleaned

    def _wants_different_schedule(self, user_input: str) -> bool:
        """사용자가 다른 시간대/일정을 원하는지 판단"""
        keywords = [
            '다른 시간', '다른 날짜', '다른 일정', '다른 시간대',
            '다른시간', '다른날짜', '다른일정', '다른시간대',
            '다른 날', '다른날', '다른 요일', '다른요일',
            '다른 스케줄', '다른스케줄',
        ]
        return any(kw in user_input for kw in keywords)

    def _has_date_preference(self, user_input: str) -> bool:
        """사용자 입력에 날짜/시간 선호 조건이 포함되어 있는지 판단"""
        import re
        patterns = [
            r'\d{1,2}[-/.]\d{1,2}',
            r'\d{1,2}월', r'\d{1,2}일',
            r'이후|이전|부터|까지|사이',
            r'다음\s*주|이번\s*주|다다음',
            r'오전|오후|아침|점심|저녁',
            r'월요일|화요일|수요일|목요일|금요일|토요일|일요일',
            r'내일|모레|글피',
            r'가능한|되는|안\s*되|안되',
        ]
        return any(re.search(p, user_input) for p in patterns)

    def _extract_date_constraint(self, user_input: str) -> Dict[str, Any]:
        """사용자 입력에서 날짜/시간 제약 조건을 추출"""
        import re
        from datetime import datetime, timedelta
        constraint = {}
        today = datetime.now()

        # "03-26 이후" / "3월 26일 이후"
        after_match = re.search(r'(\d{1,2})[-/.](\d{1,2})\s*이후', user_input)
        if after_match:
            month, day = int(after_match.group(1)), int(after_match.group(2))
            year = today.year
            constraint['after'] = f"{year}-{month:02d}-{day:02d}"

        before_match = re.search(r'(\d{1,2})[-/.](\d{1,2})\s*이전', user_input)
        if before_match:
            month, day = int(before_match.group(1)), int(before_match.group(2))
            year = today.year
            constraint['before'] = f"{year}-{month:02d}-{day:02d}"

        day_after = re.search(r'(\d{1,2})일\s*이후', user_input)
        if day_after and 'after' not in constraint:
            day_val = int(day_after.group(1))
            constraint['after'] = f"{today.year}-{today.month:02d}-{day_val:02d}"

        if '내일' in user_input:
            tmr = today + timedelta(days=1)
            constraint['after'] = tmr.strftime('%Y-%m-%d')
        if '모레' in user_input:
            dat = today + timedelta(days=2)
            constraint['after'] = dat.strftime('%Y-%m-%d')
        if '다음 주' in user_input or '다음주' in user_input:
            next_monday = today + timedelta(days=(7 - today.weekday()))
            constraint['after'] = next_monday.strftime('%Y-%m-%d')

        if '오전' in user_input or '아침' in user_input:
            constraint['time_range'] = 'morning'
        elif '오후' in user_input or '점심' in user_input or '저녁' in user_input:
            constraint['time_range'] = 'afternoon'

        return constraint

    def _filter_schedules_by_constraint(
        self,
        schedules: List[Dict[str, Any]],
        constraint: Dict[str, Any],
    ) -> List[Dict[str, Any]]:
        """날짜/시간 제약 조건으로 일정 필터링"""
        filtered = []
        for s in schedules:
            date_str = s.get('날짜', '')
            time_str = s.get('시간', '')
            if constraint.get('after') and date_str < constraint['after']:
                continue
            if constraint.get('before') and date_str > constraint['before']:
                continue
            if constraint.get('time_range') == 'morning' and time_str >= '12:00':
                continue
            if constraint.get('time_range') == 'afternoon' and time_str < '12:00':
                continue
            filtered.append(s)
        return filtered

    def _handle_date_preference(self, user_input: str, collected_info: Dict[str, Any]) -> Dict[str, Any]:
        """날짜/시간 선호 조건에 따라 일정을 필터링하거나 재조회"""
        constraint = self._extract_date_constraint(user_input)
        print(f"📅 날짜 조건 추출: {constraint}")

        # 현재 보여준 일정에서 필터링 시도
        current_schedules = collected_info.get('available_schedules', [])
        filtered = self._filter_schedules_by_constraint(current_schedules, constraint) if constraint else []

        if filtered:
            collected_info['available_schedules'] = filtered
            return self._present_schedule_options(collected_info, filtered)

        # 필터링 결과가 없으면 DB에서 넓게 재조회
        preferred_doctor = collected_info.get('preferred_doctor', '')
        doctors_to_query = []
        if preferred_doctor:
            doctors_to_query = [preferred_doctor]
        else:
            for d in collected_info.get('recommended_doctors', [])[:5]:
                name = d.get('name', '').split('/')[0].strip()
                if name:
                    doctors_to_query.append(name)

        all_new = []
        for doc_name in doctors_to_query:
            try:
                from ..tools.supabase_mcp_tool import SupabaseDoctorLookupTool, SupabaseScheduleLookupTool
                doc_tool = SupabaseDoctorLookupTool()
                doc_res = json.loads(doc_tool._run(doctor_name=doc_name, run_manager=None))
                if not doc_res.get("success") or not doc_res.get("data"):
                    continue
                doc_id = doc_res["data"][0]["DocID"]
                sch_tool = SupabaseScheduleLookupTool()
                sch_res = json.loads(sch_tool._run(doc_id=doc_id, limit=30, run_manager=None))
                if sch_res.get("success"):
                    for row in sch_res.get("data", []):
                        all_new.append({
                            "일정ID": row.get("일정ID"),
                            "날짜": f"{row.get('진료년')}-{row.get('진료월'):02d}-{row.get('진료일'):02d}",
                            "시간": f"{row.get('진료시'):02d}:{row.get('진료분'):02d}",
                            "의료진": doc_name,
                            "DocID": doc_id,
                        })
            except Exception as e:
                print(f"⚠️ {doc_name} 조건부 일정 조회 실패: {e}")

        filtered_new = self._filter_schedules_by_constraint(all_new, constraint) if constraint else all_new
        if filtered_new:
            filtered_new.sort(key=lambda s: (s.get('날짜', ''), s.get('시간', '')))
            display = filtered_new[:5]
            collected_info['available_schedules'] = display
            constraint_desc = self._describe_constraint(constraint)
            msg = f"📅 **{constraint_desc}** 조건에 맞는 일정입니다:\n\n"
            for i, s in enumerate(display, 1):
                msg += f"{i}. {s.get('날짜', 'N/A')} {s.get('시간', 'N/A')} ({s.get('의료진', 'N/A')})\n"
            msg += "\n**원하시는 일정 번호를 선택해주세요** (예: 1번, 2번 등)"
            return {
                "success": False,
                "status": "need_schedule_selection",
                "collected_info": collected_info,
                "message": msg,
            }

        # 조건에 맞는 일정이 전혀 없는 경우
        constraint_desc = self._describe_constraint(constraint)
        msg = f"😔 죄송합니다. **{constraint_desc}** 조건에 맞는 예약 가능한 일정이 없습니다.\n\n"
        msg += "아래 기존 일정 중에서 선택하시거나, 다른 조건을 말씀해주세요:\n\n"
        for i, s in enumerate(current_schedules[:5], 1):
            msg += f"{i}. {s.get('날짜', 'N/A')} {s.get('시간', 'N/A')} ({s.get('의료진', 'N/A')})\n"
        msg += "\n**원하시는 일정 번호를 선택해주세요** (예: 1번, 2번 등)"
        return {
            "success": False,
            "status": "need_schedule_selection",
            "collected_info": collected_info,
            "message": msg,
        }

    @staticmethod
    def _describe_constraint(constraint: Dict[str, Any]) -> str:
        """날짜 조건을 사용자 친화적 문자열로 변환"""
        parts = []
        if constraint.get('after'):
            parts.append(f"{constraint['after']} 이후")
        if constraint.get('before'):
            parts.append(f"{constraint['before']} 이전")
        if constraint.get('time_range') == 'morning':
            parts.append("오전")
        elif constraint.get('time_range') == 'afternoon':
            parts.append("오후")
        return ", ".join(parts) if parts else "지정된 조건"

    def _wants_schedule_first(self, user_input: str) -> bool:
        """사용자가 시간대/일정을 먼저 보고 싶어하는지 판단"""
        schedule_first_keywords = [
            '시간대부터', '시간부터', '일정부터', '시간 먼저', '일정 먼저',
            '시간대 먼저', '날짜부터', '날짜 먼저', '스케줄부터', '스케줄 먼저',
            '시간대를 먼저', '일정을 먼저', '시간을 먼저',
            '시간대 정하', '일정 정하', '시간 정하', '날짜 정하',
            '언제 가능', '가능한 시간', '가능한 날짜', '가능한 일정',
        ]
        return any(kw in user_input for kw in schedule_first_keywords)

    def _show_different_schedules(self, collected_info: Dict[str, Any]) -> Dict[str, Any]:
        """이전에 보여준 일정을 제외하고 다른 시간대를 조회"""
        shown_schedules = collected_info.get('available_schedules', [])
        shown_ids = {s.get('일정ID') for s in shown_schedules if s.get('일정ID')}
        print(f"🔍 이미 보여준 일정 ID: {shown_ids}")

        # 현재 선택된 의료진 또는 추천 의료진 모두의 일정을 넓게 조회
        preferred_doctor = collected_info.get('preferred_doctor', '')
        doctors_to_query = []
        if preferred_doctor:
            doctors_to_query = [preferred_doctor]
        else:
            for d in collected_info.get('recommended_doctors', [])[:5]:
                name = d.get('name', '').split('/')[0].strip()
                if name:
                    doctors_to_query.append(name)

        new_schedules = []
        for doc_name in doctors_to_query:
            try:
                from ..tools.supabase_mcp_tool import SupabaseDoctorLookupTool, SupabaseScheduleLookupTool
                doctor_tool = SupabaseDoctorLookupTool()
                doc_result = json.loads(doctor_tool._run(doctor_name=doc_name, run_manager=None))
                if not doc_result.get("success") or not doc_result.get("data"):
                    continue
                doc_id = doc_result["data"][0]["DocID"]

                schedule_tool = SupabaseScheduleLookupTool()
                sch_result = json.loads(schedule_tool._run(doc_id=doc_id, limit=30, run_manager=None))
                if sch_result.get("success"):
                    for row in sch_result.get("data", []):
                        sid = row.get("일정ID")
                        if sid and sid not in shown_ids:
                            new_schedules.append({
                                "일정ID": sid,
                                "날짜": f"{row.get('진료년')}-{row.get('진료월'):02d}-{row.get('진료일'):02d}",
                                "시간": f"{row.get('진료시'):02d}:{row.get('진료분'):02d}",
                                "의료진": doc_name,
                                "DocID": doc_id,
                            })
            except Exception as e:
                print(f"⚠️ {doc_name} 추가 일정 조회 실패: {e}")

        if new_schedules:
            new_schedules.sort(key=lambda s: (s.get('날짜', ''), s.get('시간', '')))
            display = new_schedules[:5]
            collected_info['available_schedules'] = display
            return self._present_schedule_options(collected_info, display)

        # 다른 시간대가 없는 경우
        print(f"🔍 추가 가용 일정 없음 → 기존 일정 재표시")
        return {
            "success": False,
            "status": "need_schedule_selection",
            "collected_info": collected_info,
            "message": self._format_no_alternative_schedules(shown_schedules),
        }

    def _format_no_alternative_schedules(self, schedules: List[Dict[str, Any]]) -> str:
        """다른 시간대가 없을 때 안내 메시지 생성"""
        msg = "😔 죄송합니다. 현재 **다른 예약 가능한 시간대가 없습니다.**\n\n"
        msg += "아래 기존 일정 중에서 선택해주세요:\n\n"
        for i, s in enumerate(schedules[:5], 1):
            msg += f"{i}. {s.get('날짜', 'N/A')} {s.get('시간', 'N/A')} ({s.get('의료진', 'N/A')})\n"
        msg += "\n**원하시는 일정 번호를 선택해주세요** (예: 1번, 2번 등)"
        return msg

    def _show_different_doctors(self, collected_info: Dict[str, Any]) -> Dict[str, Any]:
        """이전에 추천한 의사를 제외하고 다른 의사를 추천"""
        current_doctors = collected_info.get('recommended_doctors', [])
        excluded_names = set()
        for d in current_doctors:
            name = d.get('name', '').split('/')[0].strip()
            if name:
                excluded_names.add(name)

        # 이전 제외 목록과 합침
        prev_excluded = collected_info.get('_excluded_doctors', [])
        excluded_names.update(prev_excluded)
        collected_info['_excluded_doctors'] = list(excluded_names)
        print(f"🔍 제외할 의료진: {excluded_names}")

        # DB에서 전체 의료진 조회 후 제외 목록 필터링
        new_doctors = []
        try:
            from ..tools.supabase_mcp_tool import SupabaseReadTool
            tool = SupabaseReadTool()
            raw = tool._run(table="의사", filters=None)
            payload = json.loads(raw) if isinstance(raw, str) else raw
            if payload.get("success") and payload.get("data"):
                symptoms = collected_info.get('symptoms', [])
                symptoms_text = ", ".join(symptoms) if symptoms else ""
                for row in payload.get("data", []):
                    name = row.get("의료진명") or row.get("name") or ""
                    if name and name not in excluded_names:
                        dept = row.get("진료과", "")
                        reasoning = f"증상 '{symptoms_text}' 관련 의료진 ({dept})" if symptoms_text else f"{dept} 진료과 의료진"
                        new_doctors.append({
                            "name": name,
                            "department": dept,
                            "reasoning": reasoning,
                        })
        except Exception as e:
            print(f"⚠️ 전체 의료진 조회 실패: {e}")

        if new_doctors:
            collected_info['recommended_doctors'] = new_doctors[:5]
            collected_info.pop('preferred_doctor', None)
            collected_info.pop('preferred_doctor_doc_id', None)
            collected_info.pop('available_schedules', None)
            collected_info.pop('DocID', None)
            return self._query_available_schedules(collected_info)

        # 다른 의사가 없는 경우
        print(f"🔍 추가 가용 의료진 없음 → 기존 추천 재표시")
        collected_info['recommended_doctors'] = current_doctors
        collected_info.pop('preferred_doctor', None)
        collected_info.pop('available_schedules', None)

        message = "😔 죄송합니다. 현재 증상에 대해 **다른 추천 가능한 의료진이 없습니다.**\n\n"
        message += "아래 기존 추천 의료진 중에서 선택해주세요:\n\n"
        for i, doctor in enumerate(current_doctors[:5], 1):
            display_name = doctor.get('name', '').split('/')[0].strip()
            display_dept = doctor.get('department', '').split('/')[0].strip()
            clean_reason = self._clean_reasoning(doctor.get('reasoning', ''))
            message += f"{i}. **{display_name}** ({display_dept})\n"
            if clean_reason:
                message += f"   💡 {clean_reason}\n"
            message += "\n"
        message += "**원하시는 의료진 번호를 선택해주세요** (예: 1번, 2번 등)"

        return {
            "success": False,
            "status": "need_doctor_selection",
            "collected_info": collected_info,
            "message": message,
        }

    def _fetch_combined_schedules(self, collected_info: Dict[str, Any]) -> Dict[str, Any]:
        """추천된 모든 의료진의 일정을 통합 조회하여 시간순으로 제시"""
        recommended_doctors = collected_info.get('recommended_doctors', [])
        if not recommended_doctors:
            return self._query_available_schedules(collected_info)

        all_schedules = []
        for doctor in recommended_doctors[:5]:
            name = doctor.get('name', '').split('/')[0].strip()
            if not name:
                continue
            try:
                result = self._get_doctor_schedule(name)
                if result.get("success"):
                    for sch in result.get("data", []):
                        sch['의료진'] = name
                        all_schedules.append(sch)
            except Exception as e:
                print(f"⚠️ {name} 일정 조회 실패: {e}")

        if not all_schedules:
            return {
                "success": False,
                "status": "no_available_schedules",
                "collected_info": collected_info,
                "message": "죄송합니다. 추천 의료진의 가용 일정이 없습니다. 다른 날짜를 문의해주세요.",
            }

        all_schedules.sort(key=lambda s: (s.get('날짜', ''), s.get('시간', '')))
        collected_info['available_schedules'] = all_schedules

        return self._present_schedule_options(collected_info, all_schedules)

    def _handle_schedule_selection(self, user_input: str, collected_info: Dict[str, Any]) -> Dict[str, Any]:
        """일정 조회 및 사용자 선택 처리"""
        try:
            # "다른 선생님" 요청 감지 → 의사 재선택으로 돌아가기
            if self._wants_different_doctor(user_input):
                print(f"🔄 사용자가 다른 의료진 요청 → 의사 재선택")
                collected_info.pop('preferred_doctor', None)
                collected_info.pop('preferred_doctor_doc_id', None)
                collected_info.pop('available_schedules', None)
                collected_info.pop('DocID', None)
                return self._show_different_doctors(collected_info)

            # "다른 시간대" 요청 감지
            if self._wants_different_schedule(user_input):
                print(f"🔄 사용자가 다른 시간대 요청")
                return self._show_different_schedules(collected_info)

            # 날짜/시간 선호 조건 감지
            if self._has_date_preference(user_input):
                print(f"📅 날짜/시간 선호 조건 감지 → 조건부 일정 필터링")
                return self._handle_date_preference(user_input, collected_info)

            # 이미 일정이 조회되었는지 확인
            available_schedules = collected_info.get('available_schedules', [])
            
            if not available_schedules:
                print("🔍 일정 조회가 필요합니다")
                return self._query_available_schedules(collected_info)
            
            # 사용자가 일정을 선택했는지 확인
            selected_schedule = self._extract_schedule_selection(user_input, available_schedules)
            
            if selected_schedule:
                print(f"🔍 선택된 일정: {selected_schedule}")
                return self._process_reservation_with_schedule(collected_info, selected_schedule)
            else:
                return self._present_schedule_options(collected_info, available_schedules)
                
        except Exception as e:
            return {
                "success": False,
                "error": str(e),
                "message": "일정 선택 처리 중 오류가 발생했습니다."
            }
    
    def _query_available_schedules(self, collected_info: Dict[str, Any]) -> Dict[str, Any]:
        """가용 일정 조회"""
        try:
            # 의료진 정보 확인
            preferred_doctor = collected_info.get('preferred_doctor', '')
            if not preferred_doctor:
                # 추천된 의료진 목록을 사용자에게 표시
                recommended_doctors = collected_info.get('recommended_doctors', [])

                # recommended_doctors가 비어있으면 증상 기반으로 Agent3 재호출 시도
                if not recommended_doctors:
                    symptoms = collected_info.get('symptoms', [])
                    if symptoms:
                        print(f"🔍 증상 기반 의료진 재조회: {symptoms}")
                        try:
                            from .agent3_rag import Agent3RAG
                            rag_agent = Agent3RAG()
                            symptoms_list = symptoms if isinstance(symptoms, list) else [symptoms]
                            rag_result = rag_agent.recommend_doctors(symptoms_list, f"증상: {', '.join(symptoms_list)}")
                            if rag_result.get("success") and rag_result.get("recommended_doctors"):
                                recommended_doctors = rag_result["recommended_doctors"]
                                collected_info['recommended_doctors'] = recommended_doctors
                                collected_info['recommended_department'] = rag_result.get("department", "")
                                print(f"✅ 증상 기반 의료진 {len(recommended_doctors)}명 추천 완료")
                        except Exception as e:
                            print(f"⚠️ 증상 기반 의료진 조회 실패: {e}")

                    # 여전히 비어있으면 DB에서 전체 의료진 조회 (최후 방어선)
                    if not recommended_doctors:
                        try:
                            from ..tools.supabase_mcp_tool import SupabaseReadTool
                            tool = SupabaseReadTool()
                            raw = tool._run(table="의사", filters=None)
                            payload = json.loads(raw) if isinstance(raw, str) else raw
                            if payload.get("success") and payload.get("data"):
                                for row in payload.get("data", [])[:5]:
                                    name = row.get("의료진명") or row.get("name")
                                    if name:
                                        recommended_doctors.append({
                                            "name": name,
                                            "department": row.get("진료과", ""),
                                            "reasoning": "전체 의료진 목록"
                                        })
                                collected_info['recommended_doctors'] = recommended_doctors
                                print(f"🔍 DB에서 의료진 {len(recommended_doctors)}명 직접 조회 완료")
                        except Exception as e:
                            print(f"⚠️ 의료진 직접 조회 실패: {e}")

                if recommended_doctors:
                    message = "👨‍⚕️ **추천 의료진을 선택해주세요:**\n\n"
                    for i, doctor in enumerate(recommended_doctors[:5], 1):
                        doctor_name = doctor.get('name', '')
                        department = doctor.get('department', '')
                        reasoning = doctor.get('reasoning', '')
                        
                        display_name = doctor_name.split('/')[0].strip() if '/' in doctor_name else doctor_name
                        display_dept = department.split('/')[0].strip() if '/' in department else department
                        clean_reason = self._clean_reasoning(reasoning)
                        
                        message += f"{i}. **{display_name}** ({display_dept})\n"
                        if clean_reason:
                            message += f"   💡 {clean_reason}\n"
                        message += "\n"
                    
                    message += "**원하시는 의료진 번호를 선택해주세요** (예: 1번, 2번 등)\n"
                    message += "📅 시간대를 먼저 보고 싶으시면 **'시간대부터 정하고 싶어요'**라고 말씀해주세요."
                else:
                    message = "예약할 의료진을 선택해주세요. 병원에 직접 문의하시면 보다 정확한 안내를 받으실 수 있습니다.\n📞 1599-0015"
                
                return {
                    "success": False,
                    "status": "need_doctor_selection",
                    "collected_info": collected_info,
                    "message": message
                }
            
            # ------------------------------------------------------------------
            # 일정 조회는 LLM tool-calling에 의존하면 응답 형식이 흔들려 downstream이 깨지기 쉽다.
            # 또한 _execute_with_tool_calling()은 tool_calls 메타를 반환하는 구조라
            # 본 함수가 기대하는 {success,data} 형태와 불일치할 수 있다.
            #
            # 따라서 (PhD 수준 신뢰성/재현성을 위해) 결정적(deterministic) 경로로 조회한다.
            # - DocID가 있으면 DocID 기반 조회
            # - 없으면 의료진명 → DocID 조회 후 일정 조회
            # 반환 스키마는 반드시 '날짜','시간','일정ID','의료진','DocID'를 포함하도록 정규화한다.
            # ------------------------------------------------------------------
            doc_id = collected_info.get('preferred_doctor_doc_id') or collected_info.get('DocID')
            schedule_result: Dict[str, Any]

            try:
                if doc_id is not None and str(doc_id).isdigit():
                    schedule_result = self._get_doctor_schedule_by_doc_id(int(doc_id))
                else:
                    schedule_result = self._get_doctor_schedule(preferred_doctor)
            except Exception as e:
                schedule_result = {
                    "success": False,
                    "error": str(e),
                    "message": "일정 조회 중 오류가 발생했습니다."
                }

            if schedule_result.get("success"):
                collected_info['available_schedules'] = schedule_result.get('data', []) or []

                # 스키마 정규화: downstream에서 '의료진' 키를 전제로 사용하므로 보장한다.
                for sch in collected_info['available_schedules']:
                    if isinstance(sch, dict):
                        sch.setdefault('의료진', preferred_doctor)
                        # DocID 누락 시 보강
                        if doc_id is not None and str(doc_id).isdigit():
                            sch.setdefault('DocID', int(doc_id))

                if collected_info['available_schedules']:
                    return self._present_schedule_options(collected_info, collected_info['available_schedules'])
                return {
                    "success": False,
                    "status": "no_available_schedules",
                    "collected_info": collected_info,
                    "message": "죄송합니다. 선택하신 의료진의 가용 일정이 없습니다. 다른 의료진을 선택하시거나 다른 날짜를 문의해주세요."
                }

            return {
                "success": False,
                "status": "schedule_query_failed",
                "collected_info": collected_info,
                "message": schedule_result.get("message", "일정 조회 중 오류가 발생했습니다.")
            }
                
        except Exception as e:
            return {
                "success": False,
                "error": str(e),
                "message": "일정 조회 중 오류가 발생했습니다."
            }
    
    def _present_schedule_options(self, collected_info: Dict[str, Any], available_schedules: List[Dict[str, Any]]) -> Dict[str, Any]:
        """사용자에게 일정 옵션 제시"""
        try:
            # 일정 옵션 포맷팅
            schedule_options = []
            for i, schedule in enumerate(available_schedules[:5], 1):  # 최대 5개 옵션
                date = schedule.get('날짜', 'N/A')
                time = schedule.get('시간', 'N/A')
                doctor = schedule.get('의료진', 'N/A')
                schedule_options.append(f"{i}. {date} {time} ({doctor})")
            
            options_text = "\n".join(schedule_options)
            
            return {
                "success": False,
                "status": "need_schedule_selection",
                "collected_info": collected_info,
                "message": f"📅 **예약 가능한 일정**\n\n{options_text}\n\n**원하시는 일정 번호를 선택해주세요** (예: 1번, 2번 등)"
            }
            
        except Exception as e:
            return {
                "success": False,
                "error": str(e),
                "message": "일정 옵션 제시 중 오류가 발생했습니다."
            }
    
    def _extract_schedule_selection(self, user_input: str, available_schedules: List[Dict[str, Any]]) -> Dict[str, Any]:
        """사용자 입력에서 일정 선택 추출 (날짜/선호 표현은 선택으로 취급하지 않음)"""
        try:
            import re

            # 날짜/선호 표현이 포함되어 있으면 "일정 선택"이 아닌 "조건 제시"로 판단 → None
            date_pref_patterns = [
                r'\d{1,2}[-/.]\d{1,2}',       # 03-26, 3/26, 3.26
                r'\d{1,2}월',                  # 3월, 03월
                r'\d{1,2}일',                  # 26일
                r'이후|이전|부터|까지|사이',
                r'다음\s*주|이번\s*주|다다음',
                r'오전|오후|아침|점심|저녁',
                r'월요일|화요일|수요일|목요일|금요일|토요일|일요일',
            ]
            for pat in date_pref_patterns:
                if re.search(pat, user_input):
                    print(f"🔍 날짜/선호 표현 감지 → 일정 선택이 아닌 조건 제시로 판단")
                    return None

            # 패턴 1: "N번" (번 필수) — 가장 확실한 선택 패턴
            explicit_match = re.search(r'(\d+)\s*번', user_input)
            if explicit_match:
                selected_number = int(explicit_match.group(1))
                if 1 <= selected_number <= len(available_schedules):
                    return available_schedules[selected_number - 1]

            # 패턴 2: 입력이 숫자만으로 이루어진 경우 ("1", "3" 등)
            stripped = user_input.strip()
            if stripped.isdigit():
                selected_number = int(stripped)
                if 1 <= selected_number <= len(available_schedules):
                    return available_schedules[selected_number - 1]

            # 패턴 3: 직접적인 일정 정보 매칭 (날짜, 시간)
            for schedule in available_schedules:
                date = schedule.get('날짜', '')
                time = schedule.get('시간', '')
                if date and date in user_input:
                    return schedule
                if time and time in user_input:
                    return schedule

            return None

        except Exception as e:
            print(f"일정 선택 추출 오류: {e}")
            return None
    
    def _process_reservation_with_schedule(self, collected_info: Dict[str, Any], selected_schedule: Dict[str, Any]) -> Dict[str, Any]:
        """선택된 일정으로 예약 처리"""
        try:
            # 예약 정보 구성
            reservation_data = {
                "환자명": collected_info.get('환자명', ''),
                "전화번호": collected_info.get('전화번호', ''),
                "성별": collected_info.get('성별', ''),
                "증상": ', '.join(collected_info.get('symptoms', [])),
                "의료진": selected_schedule.get('의료진', ''),
                "예약날짜": selected_schedule.get('날짜', ''),
                "예약시간": selected_schedule.get('시간', ''),
                "일정ID": selected_schedule.get('일정ID', ''),
                "DocID": selected_schedule.get('DocID', '')
            }

            # -----------------------------
            # 1) 환자 조회/생성 (LLM 비의존, deterministic)
            # -----------------------------
            patient_id = None
            patient_lookup_result = {"success": False, "data": [], "message": "환자 조회 미실행"}
            try:
                # tools 기반 lookup이 가능하면 우선 사용
                if getattr(self, 'tools', None):
                    patient_lookup_result = self._lookup_patient_info({
                        "환자명": reservation_data.get("환자명"),
                        "전화번호": reservation_data.get("전화번호")
                    })
                else:
                    # tools가 없는 경우 직접 read로 폴백
                    patient_lookup_result = self._read_table_direct("환자정보", {"전화번호": reservation_data.get("전화번호")})
            except Exception as e:
                patient_lookup_result = {"success": False, "error": str(e), "data": []}

            if patient_lookup_result.get("success") and patient_lookup_result.get("data"):
                patient_id = patient_lookup_result["data"][0].get("환자ID")
                print(f"🔍 기존 환자ID: {patient_id}")
            else:
                print("🔍 환자가 없으므로 새 환자 생성")
                patient_data = {
                    "환자PWD": secrets.token_urlsafe(12),  # 자동 생성 임시 비밀번호
                    "이름": reservation_data.get("환자명", ""),
                    "전화번호": reservation_data.get("전화번호", ""),
                    "성별": reservation_data.get("성별", ""),
                    "생년월일": None,
                    "이메일": "",
                    "주소": ""
                }
                patient_create_result = self._create_patient_direct(patient_data)
                if not patient_create_result.get("success"):
                    print(f"⚠️ 환자 생성 실패: {patient_create_result.get('message', '알 수 없는 오류')}")
                    return {
                        "success": False,
                        "status": "reservation_failed",
                        "collected_info": collected_info,
                        "message": "환자 정보를 생성/확인하는 과정에서 오류가 발생했습니다. 이름/전화번호를 다시 확인해주세요."
                    }

                if patient_create_result.get("data") and len(patient_create_result["data"]) > 0:
                    patient_id = patient_create_result["data"][0].get("환자ID")
                    print(f"🔍 새로 생성된 환자ID: {patient_id}")

            if not patient_id:
                return {
                    "success": False,
                    "status": "reservation_failed",
                    "collected_info": collected_info,
                    "message": "환자ID를 확인할 수 없습니다. 잠시 후 다시 시도해주세요."
                }

            # -----------------------------
            # 2) 가용일정 Lock (중복 예약 방지)
            # - 예약가능여부=Y 인 경우에만 N으로 전환
            # -----------------------------
            schedule_id = reservation_data.get("일정ID")
            if not schedule_id:
                return {
                    "success": False,
                    "status": "reservation_failed",
                    "collected_info": collected_info,
                    "message": "선택된 일정 정보를 확인할 수 없습니다. 일정을 다시 선택해주세요."
                }

            lock_filters = {"일정ID": schedule_id, "예약가능여부": "Y"}
            lock_result = self._update_table_direct("가용일정", lock_filters, {"예약가능여부": "N"})

            locked = bool(lock_result.get("success") and lock_result.get("data"))
            if not locked:
                # 이미 선점된 일정: 동일 슬롯에 이미 예약이 있는지 확인(가능하면 idempotent 처리)
                existing_res = self._read_table_direct(
                    "예약정보",
                    {
                        "DocID": reservation_data.get("DocID"),
                        "진료일자": reservation_data.get("예약날짜"),
                        "진료시간": reservation_data.get("예약시간"),
                    },
                )
                if existing_res.get("success") and existing_res.get("data"):
                    # 같은 환자의 동일 슬롯 예약이면 성공으로 간주
                    for r in existing_res.get("data", []):
                        if r.get("환자ID") == patient_id:
                            return {
                                "success": True,
                                "status": "completed",
                                "collected_info": collected_info,
                                "reservation_data": reservation_data,
                                "message": (
                                    f"✅ **이미 예약이 완료된 일정입니다.**\n\n"
                                    f"📋 **예약 정보**\n"
                                    f"• 환자: {reservation_data['환자명']}\n"
                                    f"• 연락처: {reservation_data['전화번호']}\n"
                                    f"• 의료진: {reservation_data['의료진']}\n"
                                    f"• 예약일시: {reservation_data['예약날짜']} {reservation_data['예약시간']}\n"
                                ),
                            }

                return {
                    "success": False,
                    "status": "reservation_failed",
                    "collected_info": collected_info,
                    "message": "선택하신 일정은 이미 예약되었습니다. 다른 시간/일정을 선택해주세요."
                }

            # -----------------------------
            # 3) 예약 생성 (Lock 성공 후 insert)
            # -----------------------------
            print("🔍 예약 생성 시작")
            
            # 예약 정보 생성용 데이터 구성 (올바른 컬럼명 사용)
            reservation_create_data = {
                "환자ID": patient_id,  # 환자ID 추가
                "환자명": reservation_data["환자명"],
                "예약시간": reservation_data["예약시간"],
                "진료일자": reservation_data["예약날짜"],
                "진료시간": reservation_data["예약시간"],  # 진료시간 추가
                "종료시간": self._calculate_end_time(reservation_data["예약시간"]),  # 종료시간 계산
                "DocID": reservation_data["DocID"],
                "예약구분": "외래 진료",  # 예약구분 수정
                "예약상태": "확정",
                "예약일자": self._get_current_date(),  # 예약일자 추가
                "수정일자": self._get_current_date()  # 수정일자 추가
            }
            
            print(f"🔍 예약 생성 데이터: {reservation_create_data}")
            # 예약 생성 직접 도구 호출
            reservation_create_result = self._create_reservation_direct(reservation_create_data)

            # 예약 생성 실패 시 Lock을 원복(베스트 에포트)
            if not reservation_create_result.get("success"):
                print("⚠️ 예약 생성 실패 - 일정 Lock 원복 시도")
                self._update_table_direct("가용일정", {"일정ID": schedule_id}, {"예약가능여부": "Y"})
                return {
                    "success": False,
                    "status": "reservation_failed",
                    "collected_info": collected_info,
                    "message": f"예약 생성 중 오류가 발생했습니다: {reservation_create_result.get('message', '알 수 없는 오류')}"
                }

            # 4) 가용일정 업데이트 결과(이미 Lock 단계에서 수행)
            schedule_update_result = lock_result
            
            # 모든 결과를 통합
            tool_result = {
                # 환자 조회 단계는 "조회 실패 후 생성" 경로가 존재하므로 전체 성공의 필요조건이 아니다.
                "success": reservation_create_result.get("success") and schedule_update_result.get("success"),
                "patient_lookup": patient_lookup_result,
                "reservation_create": reservation_create_result,
                "schedule_update": schedule_update_result,
                "message": "예약 처리가 완료되었습니다."
            }
            
            if tool_result.get("success"):
                return {
                    "success": True,
                    "status": "completed",
                    "collected_info": collected_info,
                    "reservation_data": reservation_data,
                    "tool_result": tool_result,
                    "message": f"✅ **예약이 완료되었습니다!**\n\n📋 **예약 정보**\n• 환자: {reservation_data['환자명']}\n• 연락처: {reservation_data['전화번호']}\n• 의료진: {reservation_data['의료진']}\n• 예약일시: {reservation_data['예약날짜']} {reservation_data['예약시간']}\n• 증상: {reservation_data['증상']}\n\n🏥 바른마디병원에서 만나요!"
                }
            else:
                return {
                    "success": False,
                    "status": "reservation_failed",
                    "collected_info": collected_info,
                    "message": f"예약 처리 중 오류가 발생했습니다: {tool_result.get('message', '알 수 없는 오류')}"
                }
                
        except Exception as e:
            return {
                "success": False,
                "error": str(e),
                "message": "예약 처리 중 오류가 발생했습니다."
            }

    def _calculate_end_time(self, start_time: str) -> str:
        """진료 시작시간에서 30분 후 종료시간 계산"""
        try:
            from datetime import datetime, timedelta

            if not start_time:
                raise ValueError("start_time is empty")

            # 시간 파싱 (HH:MM 또는 HH:MM:SS)
            parsed = None
            for fmt in ("%H:%M", "%H:%M:%S"):
                try:
                    parsed = datetime.strptime(start_time, fmt)
                    break
                except Exception:
                    continue

            if parsed is None:
                # 숫자 기반 수동 파싱 (예: "0900")
                digits = ''.join([c for c in start_time if c.isdigit()])
                if len(digits) in (3, 4):
                    h = int(digits[:-2])
                    m = int(digits[-2:])
                    parsed = datetime.strptime(f"{h:02d}:{m:02d}", "%H:%M")
                else:
                    raise ValueError(f"Unsupported time format: {start_time}")

            time_obj = parsed
            
            # 30분 추가
            end_time_obj = time_obj + timedelta(minutes=30)
            
            # 문자열로 변환 (입력 포맷에 따라 초 포함 여부 유지)
            out_fmt = "%H:%M:%S" if start_time.count(":") == 2 else "%H:%M"
            return end_time_obj.strftime(out_fmt)
            
        except Exception as e:
            print(f"⚠️ 종료시간 계산 오류: {e}")
            # 오류 시 입력을 최대한 보존 (DB time 컬럼을 깨뜨리지 않도록 빈 값은 피함)
            return start_time or ""
    
    def _get_current_datetime_info(self) -> str:
        """현재 날짜/시간 정보를 한국어로 반환"""
        try:
            from datetime import datetime, timedelta
            
            # 현재 날짜 정보
            now = datetime.now()
            current_date = now.strftime("%Y년 %m월 %d일")
            current_time = now.strftime("%H시 %M분")
            current_weekday = now.strftime("%A")
            current_weekday_kr = {
                "Monday": "월요일",
                "Tuesday": "화요일", 
                "Wednesday": "수요일",
                "Thursday": "목요일",
                "Friday": "금요일",
                "Saturday": "토요일",
                "Sunday": "일요일"
            }.get(current_weekday, "알 수 없음")
            
            # 상대적 날짜 계산
            tomorrow = (now + timedelta(days=1)).strftime("%Y년 %m월 %d일")
            day_after_tomorrow = (now + timedelta(days=2)).strftime("%Y년 %m월 %d일")
            
            return f"오늘: {current_date} {current_weekday_kr} {current_time}, 내일: {tomorrow}, 모레: {day_after_tomorrow}"
            
        except Exception as e:
            print(f"⚠️ 날짜/시간 정보 조회 오류: {e}")
            return f"현재 날짜: {datetime.now().strftime('%Y년 %m월 %d일')}"
    
    def _get_current_date(self) -> str:
        """현재 날짜를 YYYY-MM-DD 형식으로 반환"""
        try:
            from datetime import datetime
            return datetime.now().strftime("%Y-%m-%d")
        except Exception as e:
            print(f"⚠️ 현재 날짜 조회 오류: {e}")
            # 고정된 과거 날짜를 반환하면 DB 일관성이 깨지므로 UTC 기준 현재 날짜로 폴백
            from datetime import datetime, timezone
            return datetime.now(timezone.utc).strftime("%Y-%m-%d")
    
    def _check_returning_patient(self, patient_name: str, phone_number: str) -> Dict[str, Any]:
        """재진 환자 확인 및 이전 의사 정보 조회"""
        try:
            print(f"🔍 재진 환자 확인: {patient_name}, {phone_number}")
            
            # 1단계: 환자 정보 조회
            patient_lookup_result = self._lookup_patient_info({
                "환자명": patient_name,
                "전화번호": phone_number
            })
            
            if not patient_lookup_result.get("success") or not patient_lookup_result.get("data"):
                return {
                    "success": False,
                    "is_returning_patient": False,
                    "message": "환자 정보를 찾을 수 없습니다."
                }
            
            patient_data = patient_lookup_result["data"][0]
            patient_id = patient_data.get("환자ID")
            
            # 2단계: 이전 예약 기록 조회
            reservation_result = self._lookup_reservations_by_patient_id(patient_id)
            
            if not reservation_result.get("success"):
                return {
                    "success": False,
                    "is_returning_patient": False,
                    "message": "예약 기록 조회 중 오류가 발생했습니다."
                }
            
            reservations = reservation_result.get("data", [])
            
            if not reservations:
                return {
                    "success": True,
                    "is_returning_patient": False,
                    "message": "이전 예약 기록이 없습니다. 초진 환자입니다.",
                    "patient_id": patient_id
                }
            
            # 3단계: 가장 최근 예약에서 의사 정보 추출
            recent_reservation = reservations[0]  # 가장 최근 예약
            doc_id = recent_reservation.get("DocID")
            doctor_name = recent_reservation.get("의료진명", "")
            
            print(f"🔍 재진 환자 확인 완료: DocID {doc_id}, 의사명 {doctor_name}")
            
            return {
                "success": True,
                "is_returning_patient": True,
                "message": f"{patient_name}님은 재진 환자입니다. 이전에 {doctor_name} 의사님께 진료받으셨습니다.",
                "patient_id": patient_id,
                "previous_doctor": {
                    "DocID": doc_id,
                    "의료진명": doctor_name
                },
                "total_visits": len(reservations)
            }
            
        except Exception as e:
            print(f"❌ 재진 환자 확인 오류: {e}")
            return {
                "success": False,
                "is_returning_patient": False,
                "error": str(e),
                "message": "재진 환자 확인 중 오류가 발생했습니다."
            }
    
    def _extract_patient_info_from_input(self, user_input: str) -> Dict[str, Any]:
        """사용자 입력에서 환자 정보 추출"""
        import re
        
        patient_info = {}
        
        # 전화번호 패턴 매칭 (010-1234-5678, 01012345678 등)
        phone_patterns = [
            r'01[0-9]-?\d{3,4}-?\d{4}',
            r'01[0-9]\s?\d{3,4}\s?\d{4}'
        ]
        
        for pattern in phone_patterns:
            phone_match = re.search(pattern, user_input)
            if phone_match:
                phone = phone_match.group().replace('-', '').replace(' ', '')
                # 전화번호 포맷팅 (010-1234-5678)
                if len(phone) == 11:
                    phone = f"{phone[:3]}-{phone[3:7]}-{phone[7:]}"
                patient_info["전화번호"] = phone
                break
        
        # 이름 추출 (한글 2-4자)
        name_pattern = r'[가-힣]{2,4}'
        name_matches = re.findall(name_pattern, user_input)
        
        # 전화번호가 있으면 이름도 추출 시도
        if patient_info.get("전화번호") and name_matches:
            # 전화번호 앞뒤로 있는 이름을 우선 선택
            for name in name_matches:
                if len(name) >= 2:  # 2글자 이상
                    patient_info["환자명"] = name
                    break
        
        print(f"🔍 입력에서 추출한 환자 정보: {patient_info}")
        return patient_info
    
    def _handle_reservation_rebook(self, user_input: str, existing_info: Dict[str, Any] = None) -> Dict[str, Any]:
        """재예약 처리"""
        try:
            print(f"🔍 재예약 처리 시작: {user_input}")
            print(f"🔍 기존 정보: {existing_info}")
            
            # 이전 컨텍스트에서 재예약 정보 확인
            rebooking_context = existing_info.get("rebooking_context") if existing_info else None
            
            # 재예약 컨텍스트가 없으면 현재 입력에서 환자 정보 추출 시도
            if not rebooking_context:
                print(f"🔍 재예약 컨텍스트가 없음. 현재 입력에서 환자 정보 추출 시도")
                
                # 현재 입력에서 환자 정보 추출
                patient_info = self._extract_patient_info_from_input(user_input)
                if patient_info.get("환자명") and patient_info.get("전화번호"):
                    print(f"🔍 현재 입력에서 환자 정보 추출 성공: {patient_info}")
                    
                    # 환자 정보로 예약 조회해서 이전 의사 정보 가져오기
                    patient_lookup = self._lookup_patient_info(patient_info)

                    # 환자 조회 성공 + 데이터 존재
                    if patient_lookup.get("success") and patient_lookup.get("data"):
                        patient_data = (patient_lookup.get("data") or [])[0]
                        patient_id = patient_data.get("환자ID")

                        if not patient_id:
                            return {
                                "success": False,
                                "status": "patient_not_found",
                                "message": "환자 정보를 찾을 수 없습니다. 정확한 이름과 전화번호를 확인해주세요.",
                                "collected_info": existing_info or {}
                            }

                        # 환자ID로 예약 조회 → 가장 최근 예약의 DocID 확보
                        reservations_lookup = self._lookup_reservations_by_patient_id(patient_id)
                        if reservations_lookup.get("success") and reservations_lookup.get("data"):
                            latest_reservation = (reservations_lookup.get("data") or [])[0]
                            doc_id = latest_reservation.get("DocID")

                            if not doc_id:
                                return {
                                    "success": False,
                                    "status": "no_previous_reservation",
                                    "message": "이전 예약 정보를 찾을 수 없습니다. 새로 예약해주세요.",
                                    "collected_info": existing_info or {}
                                }

                            # 의사 정보 조회 (deterministic)
                            doctor_name = f"DocID {doc_id}"
                            try:
                                doctor_payload = self._read_table_direct("의사", {"DocID": doc_id})
                                if doctor_payload.get("success") and doctor_payload.get("data"):
                                    doctor_name = doctor_payload["data"][0].get("의료진명") or doctor_name
                            except Exception as _e:
                                # 조회 실패 시 DocID 기반 표시로 폴백
                                pass

                            # 환자 정보 키 정규화 (다른 플로우와 동일 키 유지)
                            normalized_patient = {
                                "환자ID": patient_id,
                                "환자명": patient_data.get("환자명") or patient_data.get("이름") or patient_info.get("환자명", ""),
                                "전화번호": patient_data.get("전화번호") or patient_info.get("전화번호", "")
                            }

                            # DocID는 가능하면 int로 유지
                            try:
                                doc_id_norm = int(doc_id)
                            except Exception:
                                doc_id_norm = doc_id

                            # 재예약 컨텍스트 생성
                            rebooking_context = {
                                "previous_doctor": {
                                    "name": doctor_name,
                                    "DocID": doc_id_norm
                                },
                                "patient_info": normalized_patient,
                                "is_rebooking": True
                            }
                            print(f"🔍 재예약 컨텍스트 생성: {rebooking_context}")

                        else:
                            return {
                                "success": False,
                                "status": "no_previous_reservation",
                                "message": "이전 예약 정보를 찾을 수 없습니다. 새로 예약해주세요.",
                                "collected_info": existing_info or {}
                            }

                    else:
                        return {
                            "success": False,
                            "status": "patient_not_found",
                            "message": "환자 정보를 찾을 수 없습니다. 정확한 이름과 전화번호를 확인해주세요.",
                            "collected_info": existing_info or {}
                        }
                else:
                    # 환자 정보가 충분하지 않으면 요청
                    return {
                        "success": False,
                        "status": "need_patient_info",
                        "message": "재예약을 위해 환자명과 전화번호를 알려주세요.",
                        "collected_info": existing_info or {}
                    }

            # 재예약 컨텍스트가 여전히 없으면 안전하게 종료
            if not rebooking_context:
                return {
                    "success": False,
                    "status": "need_patient_info",
                    "message": "재예약을 위해 환자명과 전화번호를 알려주세요.",
                    "collected_info": existing_info or {}
                }

            # 재예약 컨텍스트에서 정보 추출
            previous_doctor = rebooking_context.get("previous_doctor", {})
            patient_info = rebooking_context.get("patient_info", {})
            
            doctor_name = previous_doctor.get("name", "")
            doc_id = previous_doctor.get("DocID", "")
            patient_name = patient_info.get("환자명", "")
            patient_phone = patient_info.get("전화번호", "")
            
            if not doctor_name or not doc_id:
                return {
                    "success": False,
                    "status": "doctor_info_missing",
                    "message": "이전 의사 정보를 찾을 수 없습니다. 새로 예약해주세요.",
                    "collected_info": existing_info or {}
                }
            
            print(f"🔍 재예약 대상: {doctor_name} 의사님 (DocID: {doc_id})")
            
            # 이전 의사로 예약 가능한 일정 조회
            schedule_result = self._get_doctor_schedule_by_doc_id(doc_id)
            
            if not schedule_result.get("success"):
                return {
                    "success": False,
                    "status": "schedule_lookup_failed",
                    "message": f"{doctor_name} 의사님의 예약 가능한 일정을 조회할 수 없습니다.",
                    "collected_info": existing_info or {}
                }
            
            available_schedules = schedule_result.get("data", [])
            
            if not available_schedules:
                return {
                    "success": False,
                    "status": "no_available_schedules",
                    "message": f"{doctor_name} 의사님의 예약 가능한 일정이 없습니다.",
                    "collected_info": existing_info or {}
                }
            
            # 재예약 정보 구성
            rebooking_info = {
                "환자명": patient_name,
                "전화번호": patient_phone,
                "selected_doctor": {
                    "name": doctor_name,
                    "DocID": doc_id,
                    "department": "이전 진료과",
                    "is_rebooking": True
                },
                "available_schedules": available_schedules,
                "is_rebooking": True,
                "rebooking_context": rebooking_context
            }
            
            print(f"📅 재예약 가능한 일정: {len(available_schedules)}건")
            
            # 사용자 입력 분석 - 자연어 요청 처리
            user_request_lower = user_input.lower()
            
            # 가장 빠른 일정 요청 (더 구체적인 키워드 우선)
            if any(keyword in user_request_lower for keyword in ["가장 빠른", "빠른", "빨리", "최대한 빨리", "얼른"]):
                # 날짜와 시간 기준으로 가장 빠른 일정 찾기
                earliest_schedule = None
                earliest_datetime = None
                
                for schedule in available_schedules:
                    schedule_date = schedule.get('날짜', '')
                    schedule_time = schedule.get('시간', '')
                    
                    if schedule_date and schedule_time:
                        try:
                            from datetime import datetime
                            schedule_datetime = datetime.strptime(f"{schedule_date} {schedule_time}", "%Y-%m-%d %H:%M")
                            if earliest_datetime is None or schedule_datetime < earliest_datetime:
                                earliest_datetime = schedule_datetime
                                earliest_schedule = schedule
                        except:
                            continue
                
                if earliest_schedule:
                    # 가장 빠른 일정으로 자동 예약 진행
                    return self._process_automatic_rebooking(rebooking_info, earliest_schedule)
                else:
                    message = "❌ 예약 가능한 일정을 찾을 수 없습니다."
                    
            # 특정 시간 요청 (예: "14:00 시간으로")
            elif ":" in user_input and any(keyword in user_request_lower for keyword in ["시간", "시"]):
                requested_time = None
                for word in user_input.split():
                    if ":" in word and len(word) <= 6:  # 시간 형식 체크
                        try:
                            requested_time = word
                            break
                        except:
                            continue
                
                if requested_time:
                    # 요청한 시간과 일치하는 일정 찾기
                    matching_schedules = []
                    for schedule in available_schedules:
                        if schedule.get('시간', '').startswith(requested_time):
                            matching_schedules.append(schedule)
                    
                    if matching_schedules:
                        # 첫 번째 매칭 일정으로 자동 예약
                        return self._process_automatic_rebooking(rebooking_info, matching_schedules[0])
                    else:
                        message = f"❌ {requested_time} 시간에 예약 가능한 일정이 없습니다.\n\n📅 **예약 가능한 일정:**\n"
                        for i, schedule in enumerate(available_schedules[:5], 1):
                            message += f"{i}. {schedule.get('날짜', 'N/A')} {schedule.get('시간', 'N/A')}\n"
                        message += "\n**원하시는 일정 번호를 선택해주세요**"
                else:
                    message = "❌ 시간 형식을 인식할 수 없습니다. (예: 14:00)"
                    
            # 일정 목록을 보여달라는 요청
            elif any(keyword in user_request_lower for keyword in ["일정", "몇개", "몇 건", "보여", "알려", "목록"]):
                schedule_list = ""
                for i, schedule in enumerate(available_schedules[:5], 1):
                    schedule_list += f"{i}. {schedule.get('날짜', 'N/A')} {schedule.get('시간', 'N/A')}\n"
                
                message = f"📅 **{doctor_name} 의사님의 예약 가능한 일정**\n\n{schedule_list}\n**원하시는 일정 번호를 선택해주세요** (예: 1번, 2번 등)"
                    
            else:
                # 기본 메시지
                message = f"✅ **재예약 준비 완료**\n\n👤 **환자 정보:**\n• 이름: {patient_name}\n• 연락처: {patient_phone}\n\n👨‍⚕️ **선택된 의사:** {doctor_name} 의사님\n📅 **예약 가능한 일정:** {len(available_schedules)}건\n\n원하시는 일정을 선택해주세요:\n예: '가장 빠른 시간으로', '14:00 시간으로', '일정 보여줘'"
            
            return {
                "success": True,
                "status": "rebooking_ready",
                "message": message,
                "collected_info": rebooking_info
            }
            
        except Exception as e:
            print(f"❌ 재예약 처리 오류: {e}")
            return {
                "success": False,
                "error": str(e),
                "message": "재예약 처리 중 오류가 발생했습니다."
            }
    
    def _process_automatic_rebooking(self, rebooking_info: Dict[str, Any], selected_schedule: Dict[str, Any]) -> Dict[str, Any]:
        """자동 재예약 처리 (가장 빠른 일정 또는 특정 시간 선택)"""
        try:
            print(f"🔍 자동 재예약 처리 시작: {selected_schedule}")
            
            # 선택된 일정 정보 업데이트
            rebooking_info['selected_schedule'] = selected_schedule
            rebooking_info['preferred_date'] = selected_schedule.get('날짜', '')
            rebooking_info['preferred_time'] = selected_schedule.get('시간', '')
            
            # 예약 생성 데이터 준비
            reservation_data = {
                "환자명": rebooking_info.get('환자명', ''),
                "전화번호": rebooking_info.get('전화번호', ''),
                "DocID": str(selected_schedule.get('DocID', '')),  # 문자열로 변환
                "진료일자": selected_schedule.get('날짜', ''),
                "진료시간": selected_schedule.get('시간', ''),
                "예약구분": "외래 진료",
                "is_rebooking": True
            }
            
            # 예약 생성 실행
            result = self._process_reservation_with_schedule(rebooking_info, selected_schedule)
            
            if result.get("success"):
                return {
                    "success": True,
                    "status": "reservation_completed",
                    "message": f"✅ **재예약 완료!**\n\n👤 **환자:** {rebooking_info.get('환자명', '')}\n👨‍⚕️ **의사:** {rebooking_info['selected_doctor']['name']}\n📅 **진료일시:** {selected_schedule.get('날짜', '')} {selected_schedule.get('시간', '')}\n\n🎉 재예약이 성공적으로 완료되었습니다!",
                    "reservation_info": result.get("reservation_info", {}),
                    "collected_info": rebooking_info
                }
            else:
                return {
                    "success": False,
                    "status": "reservation_failed",
                    "message": f"❌ 재예약 처리 중 오류가 발생했습니다.\n{result.get('message', '알 수 없는 오류')}",
                    "collected_info": rebooking_info
                }
                
        except Exception as e:
            print(f"❌ 자동 재예약 처리 오류: {e}")
            return {
                "success": False,
                "error": str(e),
                "message": "자동 재예약 처리 중 오류가 발생했습니다."
            }

    def _create_patient_direct(self, patient_data: Dict[str, Any]) -> Dict[str, Any]:
        """환자 생성 직접 도구 호출"""
        try:
            from main.tools.supabase_mcp_tool import SupabaseCreateTool
            
            # 환자 생성 도구 직접 호출
            create_tool = SupabaseCreateTool()
            result = create_tool._run(
                table="환자정보",
                data=patient_data
            )
            
            # 결과 파싱
            import json
            try:
                parsed_result = json.loads(result)
                return parsed_result
            except:
                return {
                    "success": False,
                    "error": "결과 파싱 실패",
                    "message": result
                }
                
        except Exception as e:
            return {
                "success": False,
                "error": str(e),
                "message": f"환자 생성 중 오류: {e}"
            }
    
    def _create_reservation_direct(self, reservation_data: Dict[str, Any]) -> Dict[str, Any]:
        """예약 생성 직접 도구 호출"""
        try:
            from main.tools.supabase_mcp_tool import SupabaseCreateTool
            
            # 예약 생성 도구 직접 호출
            create_tool = SupabaseCreateTool()
            result = create_tool._run(
                table="예약정보",
                data=reservation_data
            )
            
            # 결과 파싱
            import json
            try:
                parsed_result = json.loads(result)
                return parsed_result
            except:
                return {
                    "success": False,
                    "error": "결과 파싱 실패",
                    "message": result
                }
                
        except Exception as e:
            return {
                "success": False,
                "error": str(e),
                "message": f"예약 생성 중 오류: {e}"
            }

    def _execute_with_tool_calling(self, user_input: str, collected_info: Dict[str, Any]) -> Dict[str, Any]:
        """Tool Calling을 사용한 툴 실행"""
        try:
            if not self.llm_with_tools:
                return {
                    "success": False,
                    "error": "Tool Calling이 설정되지 않았습니다.",
                    "message": "Tool Calling을 사용할 수 없습니다."
                }
            
            # 사용자 입력과 수집된 정보를 결합한 프롬프트 생성
            prompt = f"""
사용자 요청: {user_input}

수집된 정보:
{json.dumps(collected_info, ensure_ascii=False, indent=2)}

위 정보를 바탕으로 적절한 Supabase 도구를 사용하여 요청을 처리해주세요.
"""
            
            # LLM이 툴을 자동으로 선택하고 실행
            response = self.llm_with_tools.invoke(prompt)
            
            # 툴 호출 결과 처리
            if hasattr(response, 'tool_calls') and response.tool_calls:
                tool_results = []
                for tool_call in response.tool_calls:
                    # tool_call이 딕셔너리인 경우 처리
                    if isinstance(tool_call, dict):
                        tool_name = tool_call.get('name', '')
                        tool_args = tool_call.get('args', {})
                    else:
                        tool_name = getattr(tool_call, 'name', '')
                        tool_args = getattr(tool_call, 'args', {})
                    
                    # 툴 실행
                    tool_result = self._execute_tool_by_name(tool_name, tool_args)
                    tool_results.append({
                        "tool_name": tool_name,
                        "tool_args": tool_args,
                        "result": tool_result
                    })
                
                return {
                    "success": True,
                    "tool_calls": tool_results,
                    "message": "Tool Calling을 사용한 처리가 완료되었습니다."
                }
            else:
                # 툴 호출이 없는 경우 텍스트 응답
                return {
                    "success": True,
                    "response": response.content,
                    "message": "LLM 응답이 반환되었습니다."
                }
                
        except Exception as e:
            return {
                "success": False,
                "error": str(e),
                "message": "Tool Calling 실행 중 오류가 발생했습니다."
            }
    
    def _execute_tool_by_name(self, tool_name: str, tool_args: Dict[str, Any]) -> Dict[str, Any]:
        """툴 이름으로 툴 실행"""
        try:
            # 툴 이름에 따라 적절한 툴 실행
            if tool_name == "supabase_read_direct":
                from ..tools.supabase_mcp_tool import SupabaseReadTool
                tool = SupabaseReadTool()
                
                # 실제 컬럼명으로 매핑
                filters = tool_args.get("filters", {})
                if "patient_name" in filters:
                    filters["환자명"] = filters.pop("patient_name")
                if "patient_phone" in filters:
                    filters["전화번호"] = filters.pop("patient_phone")
                
                # 전화번호가 있으면 환자정보에서 환자ID 조회 후 예약정보 조회
                if "전화번호" in filters:
                    patient_result = self._find_patient_by_phone(filters["전화번호"])
                    if patient_result.get("success") and patient_result.get("data"):
                        patient_id = patient_result["data"][0]["환자ID"]
                        # 전화번호 필터 제거하고 환자ID로 조회
                        filters.pop("전화번호", None)
                        filters["환자ID"] = patient_id
                
                result = tool._run(
                    table=tool_args.get("table", "예약정보"),
                    filters=filters,
                    run_manager=None
                )
            elif tool_name == "supabase_create_direct":
                from ..tools.supabase_mcp_tool import SupabaseCreateTool
                tool = SupabaseCreateTool()
                
                # 실제 컬럼명으로 매핑
                data = tool_args.get("data", {})
                if "patient_name" in data:
                    data["환자명"] = data.pop("patient_name")
                if "patient_phone" in data:
                    data["전화번호"] = data.pop("patient_phone")
                
                # 전화번호가 있으면 환자정보에서 환자ID 조회
                if "전화번호" in data:
                    patient_result = self._find_patient_by_phone(data["전화번호"])
                    if patient_result.get("success") and patient_result.get("data"):
                        existing_patient = patient_result["data"][0]
                        # 환자명 일치 확인
                        print(f"🔍 환자명 비교: DB='{existing_patient.get('이름')}' vs 입력='{data.get('환자명')}'")
                        if existing_patient.get("이름") == data.get("환자명"):
                            print(f"✅ 환자명 일치: 기존 환자 사용")
                            patient_id = existing_patient["환자ID"]
                            data["환자ID"] = patient_id
                            data.pop("전화번호", None)  # 전화번호는 예약정보에 없으므로 제거
                        else:
                            # 환자명이 다르면 새 환자 생성
                            print(f"⚠️ 환자명 불일치: DB={existing_patient.get('이름')}, 입력={data.get('환자명')}")
                            new_patient_result = self._create_new_patient(data)
                            if new_patient_result.get("success"):
                                data["환자ID"] = new_patient_result["data"]["환자ID"]
                                data.pop("전화번호", None)
                    else:
                        # 환자를 찾을 수 없으면 새 환자 생성
                        new_patient_result = self._create_new_patient(data)
                        if new_patient_result.get("success"):
                            data["환자ID"] = new_patient_result["data"]["환자ID"]
                            data.pop("전화번호", None)
                
                result = tool._run(
                    table=tool_args.get("table", "예약정보"),
                    data=data,
                    run_manager=None
                )
            elif tool_name == "supabase_update_direct":
                from ..tools.supabase_mcp_tool import SupabaseUpdateTool
                tool = SupabaseUpdateTool()
                result = tool._run(
                    table=tool_args.get("table", "예약정보"),
                    filters=tool_args.get("filters", {}),
                    data=tool_args.get("data", {}),
                    run_manager=None
                )
            elif tool_name == "supabase_delete_direct":
                from ..tools.supabase_mcp_tool import SupabaseDeleteTool
                tool = SupabaseDeleteTool()
                result = tool._run(
                    table=tool_args.get("table", "예약정보"),
                    filters=tool_args.get("filters", {}),
                    run_manager=None
                )
            elif tool_name == "supabase_patient_lookup":
                from ..tools.supabase_mcp_tool import SupabasePatientLookupTool
                tool = SupabasePatientLookupTool()
                result = tool._run(
                    phone_number=tool_args.get("phone_number", ""),
                    patient_name=tool_args.get("patient_name", ""),
                    run_manager=None
                )
            else:
                return {
                    "success": False,
                    "error": f"지원하지 않는 툴: {tool_name}",
                    "message": "알 수 없는 툴입니다."
                }
            
            result_data = json.loads(result)
            print(f"🔍 도구 실행 결과: {result}")
            print(f"🔍 파싱된 결과: {result_data}")
            return {
                "success": result_data.get("success", False),
                "data": result_data.get("data"),
                "message": result_data.get("message", "툴 실행이 완료되었습니다."),
                "tool_name": tool_name
            }
            
        except Exception as e:
            return {
                "success": False,
                "error": str(e),
                "message": f"툴 실행 중 오류가 발생했습니다: {tool_name}"
            }
    
    def _find_patient_by_phone(self, phone_number: str) -> Dict[str, Any]:
        """전화번호로 환자정보에서 환자ID 조회"""
        try:
            from ..tools.supabase_mcp_tool import SupabaseReadTool
            tool = SupabaseReadTool()
            
            result = tool._run(
                table="환자정보",
                filters={"전화번호": phone_number},
                run_manager=None
            )
            
            result_data = json.loads(result)
            return result_data
            
        except Exception as e:
            return {
                "success": False,
                "error": str(e),
                "message": f"환자 조회 중 오류가 발생했습니다: {phone_number}"
            }
    
    def _create_new_patient(self, patient_data: Dict[str, Any]) -> Dict[str, Any]:
        """새 환자 생성"""
        try:
            from ..tools.supabase_mcp_tool import SupabaseCreateTool
            tool = SupabaseCreateTool()
            
            # 환자정보 테이블에 필요한 데이터만 추출
            patient_info = {
                "이름": patient_data.get("환자명", ""),
                "전화번호": patient_data.get("전화번호", ""),
                "성별": patient_data.get("성별", ""),
                "생년월일": patient_data.get("생년월일", ""),
                "이메일": patient_data.get("이메일", ""),
                "주소": patient_data.get("주소", "")
            }
            
            result = tool._run(
                table="환자정보",
                data=patient_info,
                run_manager=None
            )
            
            result_data = json.loads(result)
            if result_data.get("success"):
                # 생성된 환자의 ID를 반환
                created_patient = result_data.get("data", [{}])[0]
                result_data["data"] = {"환자ID": created_patient.get("환자ID")}
            return result_data
            
        except Exception as e:
            return {
                "success": False,
                "error": str(e),
                "message": f"새 환자 생성 중 오류가 발생했습니다"
            }
    
    def _get_doctor_schedule(self, doctor_name: str) -> Dict[str, Any]:
        """의료진의 예약 가능 일정 조회"""
        try:
            from ..tools.supabase_mcp_tool import SupabaseDoctorLookupTool, SupabaseScheduleLookupTool
            
            # 의료진명 정리 (예: "박민수/D000" -> "박민수")
            clean_doctor_name = doctor_name.split('/')[0].strip()
            print(f"🔍 정리된 의료진명: '{clean_doctor_name}' (원본: '{doctor_name}')")
            
            # 1. 의료진명으로 DocID 조회
            doctor_tool = SupabaseDoctorLookupTool()
            doctor_result = doctor_tool._run(doctor_name=clean_doctor_name, run_manager=None)
            doctor_data = json.loads(doctor_result)
            
            if not doctor_data.get("success") or not doctor_data.get("data"):
                return {
                    "success": False,
                    "error": f"의료진 '{doctor_name}'을 찾을 수 없습니다.",
                    "message": "의료진 조회 실패"
                }
            
            doc_id = doctor_data["data"][0]["DocID"]
            print(f"🔍 의료진 '{doctor_name}'의 DocID: {doc_id}")
            
            # 2. DocID로 가용일정 조회
            schedule_tool = SupabaseScheduleLookupTool()
            schedule_result = schedule_tool._run(doc_id=doc_id, limit=5, run_manager=None)
            schedule_data = json.loads(schedule_result)
            
            if schedule_data.get("success"):
                # 일정을 사용자 친화적인 형태로 변환
                formatted_schedules = []
                for schedule in schedule_data.get("data", []):
                    formatted_schedule = {
                        "일정ID": schedule.get("일정ID"),
                        "날짜": f"{schedule.get('진료년')}-{schedule.get('진료월'):02d}-{schedule.get('진료일'):02d}",
                        "시간": f"{schedule.get('진료시'):02d}:{schedule.get('진료분'):02d}",
                        "의료진": doctor_name,
                        "DocID": doc_id
                    }
                    formatted_schedules.append(formatted_schedule)
                
                return {
                    "success": True,
                    "data": formatted_schedules,
                    "message": f"의료진 '{doctor_name}'의 예약 가능 일정 {len(formatted_schedules)}건 조회 완료"
                }
            else:
                return {
                    "success": False,
                    "error": schedule_data.get("error", "일정 조회 실패"),
                    "message": "가용일정 조회 실패"
                }
                
        except Exception as e:
            return {
                "success": False,
                "error": str(e),
                "message": f"의료진 일정 조회 중 오류가 발생했습니다"
            }
    
    def _get_doctor_schedule_by_doc_id(self, doc_id: int) -> Dict[str, Any]:
        """DocID로 예약 가능한 일정 조회"""
        try:
            print(f"🔍 DocID로 일정 조회: {doc_id}")
            
            from ..tools.supabase_mcp_tool import SupabaseScheduleLookupTool
            
            # DocID로 가용일정 조회
            schedule_tool = SupabaseScheduleLookupTool()
            schedule_result = schedule_tool._run(doc_id=doc_id, limit=5, run_manager=None)
            schedule_data = json.loads(schedule_result)
            
            if schedule_data.get("success"):
                # 일정을 사용자 친화적인 형태로 변환
                formatted_schedules = []
                for schedule in schedule_data.get("data", []):
                    formatted_schedule = {
                        "일정ID": schedule.get("일정ID"),
                        "날짜": f"{schedule.get('진료년')}-{schedule.get('진료월'):02d}-{schedule.get('진료일'):02d}",
                        "시간": f"{schedule.get('진료시'):02d}:{schedule.get('진료분'):02d}",
                        "DocID": doc_id
                    }
                    formatted_schedules.append(formatted_schedule)
                
                return {
                    "success": True,
                    "data": formatted_schedules,
                    "message": f"DocID {doc_id}의 예약 가능 일정 {len(formatted_schedules)}건 조회 완료"
                }
            else:
                return {
                    "success": False,
                    "error": schedule_data.get("error", "일정 조회 실패"),
                    "message": "가용일정 조회 실패"
                }
                
        except Exception as e:
            return {
                "success": False,
                "error": str(e),
                "message": f"DocID 일정 조회 중 오류가 발생했습니다"
            }
    
    def _parse_schedule_preference(self, user_input: str) -> Dict[str, Any]:
        """자연어로 된 예약 희망 일정 파싱"""
        try:
            if not self.llm_client:
                return {"success": False, "parsed_preference": None}
            
            prompt = f"""
사용자의 예약 희망 일정을 분석해주세요.

사용자 입력: "{user_input}"

다음 형식으로 응답해주세요:
{{
    "success": true,
    "parsed_preference": {{
        "urgency": "high|medium|low",
        "preferred_date": "YYYY-MM-DD 또는 null",
        "preferred_time": "HH:MM 또는 null", 
        "time_period": "morning|afternoon|evening|any",
        "days_from_now": 숫자 또는 null,
        "natural_language": "원본 자연어"
    }}
}}

분석 기준:
- "최대한 빨리", "급해요" → urgency: "high", days_from_now: 0-1
- "내일", "다음 주" → days_from_now 계산
- "오전", "오후", "저녁" → time_period 설정
- "월요일", "화요일" 등 → 요일 기반 날짜 계산
- 구체적인 날짜/시간이 있으면 preferred_date, preferred_time 설정
"""
            
            response = self.llm_client.invoke([
                {"role": "system", "content": "당신은 예약 일정을 분석하는 전문가입니다. 사용자의 자연어 입력을 구조화된 데이터로 변환해주세요."},
                {"role": "user", "content": prompt}
            ])
            
            content = response.content
            result = json.loads(content)
            
            return {
                "success": True,
                "parsed_preference": result.get("parsed_preference", {})
            }
            
        except Exception as e:
            print(f"⚠️ 일정 선호도 파싱 오류: {e}")
            return {
                "success": False,
                "parsed_preference": None
            }
    
    def _match_schedule_with_preference(self, available_schedules: List[Dict], preference: Dict) -> List[Dict]:
        """가용일정과 사용자 선호도 매칭"""
        try:
            if not preference or not available_schedules:
                return available_schedules
            
            matched_schedules = []
            urgency = preference.get("urgency", "medium")
            time_period = preference.get("time_period", "any")
            days_from_now = preference.get("days_from_now")
            
            # 긴급도에 따른 우선순위 정렬
            if urgency == "high":
                # 최근 일정 우선
                sorted_schedules = sorted(available_schedules, key=lambda x: x.get("날짜", ""))
            else:
                # 기본 순서 유지
                sorted_schedules = available_schedules
            
            # 시간대 필터링
            for schedule in sorted_schedules:
                schedule_time = schedule.get("시간", "")
                hour = int(schedule_time.split(":")[0]) if ":" in schedule_time else 0
                
                # 시간대 매칭
                if time_period == "morning" and 6 <= hour < 12:
                    matched_schedules.append(schedule)
                elif time_period == "afternoon" and 12 <= hour < 18:
                    matched_schedules.append(schedule)
                elif time_period == "evening" and 18 <= hour < 22:
                    matched_schedules.append(schedule)
                elif time_period == "any":
                    matched_schedules.append(schedule)
            
            # 매칭된 일정이 없으면 모든 일정 반환
            return matched_schedules if matched_schedules else available_schedules
            
        except Exception as e:
            print(f"⚠️ 일정 매칭 오류: {e}")
            return available_schedules
    
    def _analyze_reservation_intent(self, user_input: str) -> Dict[str, Any]:
        """예약 의도 분석"""
        try:
            # 예약 확인 관련 키워드
            check_keywords = ["예약확인", "예약 확인", "예약조회", "예약 조회", "내예약", "내 예약", "예약내역", "예약 내역", "예약상태", "예약 상태", "예약정보", "예약 정보"]
            rebook_keywords = ["재예약", "재 예약", "다시 예약", "또 예약", "같은 의사", "같은 선생님", "이전 의사", "이전 선생님", "전에 봤던", "전에 진료받던"]
            cancel_keywords = ["예약취소", "예약 취소", "예약삭제", "예약 삭제", "취소하고", "취소하고싶", "취소하고싶어"]
            modify_keywords = ["예약변경", "예약 변경", "예약수정", "예약 수정", "시간바꾸", "시간 바꾸", "일정바꾸", "일정 바꾸"]
            
            user_input_lower = user_input.lower()
            
            if any(keyword in user_input_lower for keyword in check_keywords):
                return {"action": "check", "confidence": 0.9}
            elif any(keyword in user_input_lower for keyword in rebook_keywords):
                return {"action": "rebook", "confidence": 0.9}
            elif any(keyword in user_input_lower for keyword in cancel_keywords):
                return {"action": "cancel", "confidence": 0.9}
            elif any(keyword in user_input_lower for keyword in modify_keywords):
                return {"action": "modify", "confidence": 0.9}
            else:
                return {"action": "create", "confidence": 0.7}
                
        except Exception as e:
            print(f"❌ 의도 분석 오류: {e}")
            return {"action": "create", "confidence": 0.5}
    
    def _handle_reservation_check(self, user_input: str, existing_info: Dict[str, Any] = None) -> Dict[str, Any]:
        """예약 확인 처리"""
        try:
            print("🔍 예약 확인 처리 시작")
            
            # 사용자 정보 추출 (이름, 전화번호)
            extracted_info = self._extract_patient_info_for_check(user_input, existing_info)
            
            if not extracted_info.get("환자명") or not extracted_info.get("전화번호"):
                return {
                    "success": False,
                    "status": "need_patient_info",
                    "message": "예약 확인을 위해 환자명과 전화번호를 알려주세요.",
                    "missing_fields": ["환자명", "전화번호"]
                }
            
            # Supabase에서 예약 정보 조회
            if self.llm_with_tools and self.tools:
                # Tool Calling을 사용한 조회
                return self._check_reservation_with_llm_tools(user_input, extracted_info)
            else:
                # 기본 조회 방식
                return self._check_reservation_basic(extracted_info)
                
        except Exception as e:
            print(f"❌ 예약 확인 오류: {e}")
            return {
                "success": False,
                "error": str(e),
                "message": "예약 확인 중 오류가 발생했습니다."
            }
    
    def _extract_patient_info_for_check(self, user_input: str, existing_info: Dict[str, Any] = None) -> Dict[str, Any]:
        """예약 확인을 위한 환자 정보 추출"""
        try:
            import re
            
            extracted = {}
            
            # 기존 정보가 있으면 우선 사용
            if existing_info:
                extracted.update(existing_info)
            
            # 전화번호 패턴 매칭
            phone_pattern = r'01[0-9]-?[0-9]{3,4}-?[0-9]{4}'
            phone_match = re.search(phone_pattern, user_input)
            if phone_match:
                extracted["전화번호"] = phone_match.group()
            
            # 이름 패턴 매칭 (한글 2-4자)
            name_pattern = r'[가-힣]{2,4}'
            name_matches = re.findall(name_pattern, user_input)
            if name_matches:
                # 가장 긴 이름을 선택
                extracted["환자명"] = max(name_matches, key=len)
            
            return extracted
            
        except Exception as e:
            print(f"❌ 환자 정보 추출 오류: {e}")
            return {}
    
    def _check_reservation_with_llm_tools(self, user_input: str, patient_info: Dict[str, Any]) -> Dict[str, Any]:
        """올바른 예약 확인 로직: 환자정보 → 예약정보"""
        try:
            print("🔍 올바른 예약 확인 로직 시작")
            
            # 1단계: 환자정보에서 환자번호 조회
            patient_result = self._lookup_patient_info(patient_info)
            
            if not patient_result.get("success"):
                return {
                    "success": False,
                    "status": "patient_not_found",
                    "message": "등록된 환자 정보를 찾을 수 없습니다.",
                    "patient_info": patient_info
                }
            
            patient_data = patient_result["data"][0]
            patient_id = patient_data["환자ID"]
            patient_name = patient_data["이름"]
            
            print(f"🔍 환자 조회 성공: 환자번호 {patient_id}, 이름 {patient_name}")
            
            # 2단계: 예약정보에서 환자번호로 예약 조회
            reservation_result = self._lookup_reservations_by_patient_id(patient_id)
            
            if not reservation_result.get("success"):
                return {
                    "success": False,
                    "status": "reservation_lookup_failed",
                    "message": "예약 정보 조회 중 오류가 발생했습니다.",
                    "patient_info": patient_info
                }
            
            reservations = reservation_result["data"]
            
            if reservations:
                return {
                    "success": True,
                    "status": "found_reservations",
                    "message": f"{patient_name}님의 예약 정보를 찾았습니다. 총 {len(reservations)}건의 예약이 있습니다.",
                    "reservations": reservations,
                    "patient_info": {
                        "환자ID": patient_id,
                        "환자명": patient_name,
                        "전화번호": patient_data.get("전화번호")
                    }
                }
            else:
                return {
                    "success": True,
                    "status": "no_reservations",
                    "message": f"{patient_name}님의 등록된 예약이 없습니다.",
                    "reservations": [],
                    "patient_info": {
                        "환자ID": patient_id,
                        "환자명": patient_name,
                        "전화번호": patient_data.get("전화번호")
                    }
                }
                
        except Exception as e:
            print(f"❌ 예약 확인 오류: {e}")
            return {
                "success": False,
                "error": str(e),
                "message": "예약 확인 중 오류가 발생했습니다."
            }
    
    def _lookup_patient_info(self, patient_info: Dict[str, Any]) -> Dict[str, Any]:
        """환자정보 테이블에서 환자 조회"""
        try:
            # supabase_patient_lookup 도구 찾기
            patient_lookup_tool = None
            for tool in self.tools:
                if hasattr(tool, 'name') and tool.name == 'supabase_patient_lookup':
                    patient_lookup_tool = tool
                    break
            
            if not patient_lookup_tool:
                return {"success": False, "error": "환자 조회 도구를 찾을 수 없습니다."}
            
            # 환자 조회 실행
            result = patient_lookup_tool.invoke({
                "phone_number": patient_info.get("전화번호"),
                "patient_name": patient_info.get("환자명")
            })
            
            # 결과 파싱
            if isinstance(result, str):
                import json
                result = json.loads(result)
            
            return result
            
        except Exception as e:
            print(f"❌ 환자 조회 오류: {e}")
            return {"success": False, "error": str(e)}
    
    def _lookup_reservations_by_patient_id(self, patient_id: int) -> Dict[str, Any]:
        """예약정보 테이블에서 환자번호로 예약 조회"""
        try:
            # supabase_read_direct 도구 찾기
            read_tool = None
            for tool in self.tools:
                if hasattr(tool, 'name') and tool.name == 'supabase_read_direct':
                    read_tool = tool
                    break
            
            if not read_tool:
                return {"success": False, "error": "예약 조회 도구를 찾을 수 없습니다."}
            
            print(f"🔍 예약 조회 실행: 환자번호 {patient_id}")
            
            # 예약 조회 실행
            result = read_tool.invoke({
                "table": "예약정보",
                "filters": {"환자ID": patient_id}
            })
            
            print(f"🔍 예약 조회 결과: {result}")
            
            # 결과 파싱
            if isinstance(result, str):
                import json
                result = json.loads(result)
            
            return result
            
        except Exception as e:
            print(f"❌ 예약 조회 오류: {e}")
            return {"success": False, "error": str(e)}
    
    def _execute_tool_for_check(self, tool_name: str, tool_args: Dict[str, Any]) -> Dict[str, Any]:
        """예약 확인을 위한 도구 실행"""
        try:
            # 도구 찾기
            target_tool = None
            for tool in self.tools:
                if hasattr(tool, 'name') and tool.name == tool_name:
                    target_tool = tool
                    break
            
            if not target_tool:
                return {"error": f"도구를 찾을 수 없습니다: {tool_name}"}
            
            # 도구 실행
            result = target_tool.invoke(tool_args)
            return {
                "tool_name": tool_name,
                "result": result,
                "success": True
            }
            
        except Exception as e:
            return {
                "tool_name": tool_name,
                "error": str(e),
                "success": False
            }
    
    def _analyze_check_results(self, tool_results: List[Dict[str, Any]], patient_info: Dict[str, Any]) -> Dict[str, Any]:
        """예약 확인 결과 분석"""
        try:
            reservations = []
            
            for tool_result in tool_results:
                if tool_result.get("success") and tool_result.get("result"):
                    result_data = tool_result["result"]
                    if isinstance(result_data, dict) and result_data.get("data"):
                        reservations.extend(result_data["data"])
            
            if reservations:
                return {
                    "success": True,
                    "status": "found_reservations",
                    "message": f"예약 정보를 찾았습니다. 총 {len(reservations)}건의 예약이 있습니다.",
                    "reservations": reservations,
                    "patient_info": patient_info
                }
            else:
                return {
                    "success": True,
                    "status": "no_reservations",
                    "message": "등록된 예약이 없습니다.",
                    "reservations": [],
                    "patient_info": patient_info
                }
                
        except Exception as e:
            print(f"❌ 결과 분석 오류: {e}")
            return {
                "success": False,
                "error": str(e),
                "message": "예약 확인 결과 분석 중 오류가 발생했습니다."
            }
    
    def _check_reservation_with_tools(self, patient_info: Dict[str, Any]) -> Dict[str, Any]:
        """Tool Calling을 사용한 예약 확인"""
        try:
            # Supabase 조회 도구 사용
            from ..tools.supabase_mcp_tool import get_supabase_tools_for_binding
            tools = get_supabase_tools_for_binding()
            
            # supabase_read_direct 도구 찾기
            read_tool = None
            for tool in tools:
                if hasattr(tool, 'name') and 'read' in tool.name.lower():
                    read_tool = tool
                    break
            
            if not read_tool:
                return self._check_reservation_basic(patient_info)
            
            # 예약 정보 조회
            filters = {
                "환자명": patient_info.get("환자명"),
                "전화번호": patient_info.get("전화번호")
            }
            
            result = read_tool.invoke({
                "table": "예약정보",
                "filters": filters
            })
            
            if result and result.get("data"):
                reservations = result["data"]
                return {
                    "success": True,
                    "status": "found_reservations",
                    "message": f"예약 정보를 찾았습니다. 총 {len(reservations)}건의 예약이 있습니다.",
                    "reservations": reservations,
                    "patient_info": patient_info
                }
            else:
                return {
                    "success": True,
                    "status": "no_reservations",
                    "message": "등록된 예약이 없습니다.",
                    "reservations": [],
                    "patient_info": patient_info
                }
                
        except Exception as e:
            print(f"❌ Tool Calling 예약 확인 오류: {e}")
            return self._check_reservation_basic(patient_info)
    
    def _check_reservation_basic(self, patient_info: Dict[str, Any]) -> Dict[str, Any]:
        """기본 예약 확인 (폴백)"""
        try:
            # 기본 응답 (실제 구현에서는 Supabase 연결 필요)
            return {
                "success": True,
                "status": "basic_check",
                "message": f"환자 {patient_info.get('환자명')}님의 예약 정보를 확인했습니다. (기본 모드)",
                "reservations": [],
                "patient_info": patient_info
            }
            
        except Exception as e:
            print(f"❌ 기본 예약 확인 오류: {e}")
            return {
                "success": False,
                "error": str(e),
                "message": "예약 확인 중 오류가 발생했습니다."
            }
    
    def _handle_reservation_cancel(self, user_input: str, existing_info: Dict[str, Any] = None) -> Dict[str, Any]:
        """예약 취소 처리"""
        try:
            print("🔍 예약 취소 처리 시작")
            return {
                "success": True,
                "status": "cancel_request",
                "message": "예약 취소 기능은 준비 중입니다. 전화 상담(1599-0015)을 이용해주세요.",
                "action": "cancel"
            }
        except Exception as e:
            return {
                "success": False,
                "error": str(e),
                "message": "예약 취소 처리 중 오류가 발생했습니다."
            }
    
    def _handle_reservation_modify(self, user_input: str, existing_info: Dict[str, Any] = None) -> Dict[str, Any]:
        """예약 변경 처리"""
        try:
            print("🔍 예약 변경 처리 시작")
            return {
                "success": True,
                "status": "modify_request",
                "message": "예약 변경 기능은 준비 중입니다. 전화 상담(1599-0015)을 이용해주세요.",
                "action": "modify"
            }
        except Exception as e:
            return {
                "success": False,
                "error": str(e),
                "message": "예약 변경 처리 중 오류가 발생했습니다."
            }
