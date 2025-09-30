"""
에이전트3: RAG 기반 증상-의료진 매핑
기존 rag_doctor_agent를 활용하여 증상을 받아 적절한 의료진을 추천
"""
import sys
import os
from typing import Dict, List, Any, Optional
import json

# 기존 rag_doctor_agent 경로 추가
current_dir = os.path.dirname(os.path.abspath(__file__))
rag_agent_path = os.path.join(os.path.dirname(os.path.dirname(current_dir)), "rag_doctor_agent")
sys.path.append(rag_agent_path)

class Agent3RAG:
    """RAG 기반 증상-의료진 매핑 에이전트"""
    
    def __init__(self):
        self.rag_pipeline = None
        self._initialize_rag_pipeline()
    
    def _initialize_rag_pipeline(self):
        """기존 RAG 파이프라인 초기화"""
        try:
            # rag_doctor_agent 폴더에서 import
            import sys
            import os
            sys.path.append(os.path.join(os.path.dirname(__file__), '../../../rag_doctor_agent'))
            
            from a2a_wrapper import rag_wrapper
            self.rag_pipeline = rag_wrapper
            print("✅ RAG 파이프라인 초기화 완료")
        except ImportError as e:
            print(f"⚠️ RAG 파이프라인 초기화 실패: {e}")
            print("기본 매핑 로직을 사용합니다.")
            self.rag_pipeline = None
        except Exception as e:
            print(f"❌ RAG 파이프라인 초기화 오류: {e}")
            self.rag_pipeline = None
    
    def recommend_doctors(self, symptoms: List[str], additional_info: str = "") -> Dict[str, Any]:
        """
        증상을 기반으로 적절한 의료진 추천
        
        Args:
            symptoms: 증상 리스트
            additional_info: 추가 정보 (선호 시간, 진료과 등)
            
        Returns:
            추천 의료진 정보
        """
        try:
            if not symptoms:
                return {
                    "success": False,
                    "error": "증상 정보가 제공되지 않았습니다.",
                    "message": "어떤 증상이 있으신지 알려주세요."
                }
            
            # RAG 파이프라인이 있으면 사용, 없으면 기본 로직 사용
            if self.rag_pipeline:
                return self._rag_based_recommendation(symptoms, additional_info)
            else:
                return self._rule_based_recommendation(symptoms, additional_info)
                
        except Exception as e:
            return {
                "success": False,
                "error": str(e),
                "message": "의료진 추천 중 오류가 발생했습니다."
            }
    
    def _rag_based_recommendation(self, symptoms: List[str], additional_info: str) -> Dict[str, Any]:
        """RAG 파이프라인을 사용한 추천"""
        try:
            # RAG 에이전트 직접 호출
            from rag_doctor_agent.main.agent.graph import build_and_run_agent
            
            input_data = {
                "symptoms": symptoms,
                "additional_info": additional_info,
                "query": f"증상: {', '.join(symptoms)}. {additional_info}"
            }
            
            print(f"🔍 RAG 에이전트 호출: {input_data}")
            
            # RAG 에이전트 실행
            result = build_and_run_agent(input_data)
            
            print(f"📝 RAG 에이전트 결과: {result}")
            
            # 결과 파싱
            if result:
                # result가 Pydantic 모델인 경우
                if hasattr(result, 'model_dump'):
                    result_dict = result.model_dump(by_alias=True)
                else:
                    result_dict = result
                
                recommended_doctors = []
                if "top_k_suggestions" in result_dict:
                    for suggestion in result_dict["top_k_suggestions"]:
                        if suggestion and suggestion.get("의료진명") and suggestion.get("의료진명") != "None":
                            raw_name = suggestion.get("의료진명", "")
                            clean_name = raw_name.split('/')[0].strip() if '/' in raw_name else raw_name
                            raw_dept = suggestion.get("진료과", "")
                            clean_dept = raw_dept.split('/')[0].strip() if '/' in raw_dept else raw_dept
                            if not clean_name:
                                continue
                            recommended_doctors.append({
                                "name": clean_name,
                                "department": clean_dept,
                                "reasoning": suggestion.get("이유", ""),
                                "symptoms": suggestion.get("환자의 구체적인 증상", [])
                            })
                
                raw_dept_main = result_dict.get("dept", "")
                department = raw_dept_main.split('/')[0].strip() if '/' in raw_dept_main else raw_dept_main
                
                # RAG가 결과를 반환했지만 유효한 의료진이 없는 경우 → 룰 기반 폴백
                if not recommended_doctors:
                    print(f"⚠️ RAG 결과에 유효한 의료진 없음 → 규칙 기반 폴백")
                    return self._rule_based_recommendation(symptoms, additional_info)

                confidence = min(0.9, 0.5 + (len(recommended_doctors) * 0.1))
                
                return {
                    "success": True,
                    "recommended_doctors": recommended_doctors,
                    "department": department,
                    "confidence": confidence,
                    "reasoning": f"RAG 파이프라인을 통한 {len(recommended_doctors)}명의 의료진 추천",
                    "source": "RAG 파이프라인"
                }
            else:
                return self._rule_based_recommendation(symptoms, additional_info)
                
        except Exception as e:
            print(f"RAG 파이프라인 오류: {e}")
            import traceback
            traceback.print_exc()
            return self._rule_based_recommendation(symptoms, additional_info)
    
    def _rule_based_recommendation(self, symptoms: List[str], additional_info: str) -> Dict[str, Any]:
        """규칙 기반 추천 (RAG 실패 시 폴백)"""
        
        # 증상별 진료과 매핑 규칙 (DB 실제 진료과명 기준)
        symptom_to_department = {
            # 관절/정형외과 관련
            "무릎": "정형외과", "어깨": "정형외과", "팔꿈치": "정형외과",
            "발목": "정형외과", "손목": "정형외과",
            "관절": "정형외과", "부상": "정형외과",
            "인공관절": "정형외과", "스포츠손상": "정형외과",
            "관절내시경": "정형외과",

            # 척추/신경외과 관련
            "목": "신경외과", "등": "신경외과", "허리": "신경외과",
            "디스크": "신경외과", "척추": "신경외과", "요통": "신경외과",
            "협착증": "신경외과", "척추내시경": "신경외과",

            # 뇌/신경과 관련
            "두통": "신경과", "어지럼": "신경과",
            "치매": "신경과", "뇌졸중": "신경과", "뇌": "신경과",
            "건망증": "신경과", "신경통": "신경과",

            # 내과 관련
            "복통": "내과", "소화": "내과", "위": "내과", "장": "내과",
            "내시경": "내과", "검진": "내과", "비만": "내과",
            "당뇨": "내과", "고혈압": "내과", "고지혈": "내과",
            "갑상선": "내과",

            # 통증 관련 (마취통증의학과)
            "통증": "마취통증의학과", "신경": "마취통증의학과",

            # 응급의학과 관련
            "응급": "응급의학과", "긴급": "응급의학과", "사고": "응급의학과"
        }
        
        # 증상 분석
        symptoms_text = " ".join(symptoms).lower()
        matched_departments = []
        
        for symptom, department in symptom_to_department.items():
            if symptom in symptoms_text:
                if department not in matched_departments:
                    matched_departments.append(department)
        
        # 기본 진료과 설정
        if not matched_departments:
            primary_department = "내과"  # 기본값
            confidence = 0.5
        else:
            primary_department = matched_departments[0]
            confidence = min(0.9, 0.6 + len(matched_departments) * 0.1)
        
        recommended_doctors = self._get_doctors_by_department(primary_department, symptoms)
        
        return {
            "success": True,
            "recommended_doctors": recommended_doctors,
            "department": primary_department,
            "confidence": confidence,
            "reasoning": f"증상 '{', '.join(symptoms)}'에 따라 {primary_department}을 추천합니다.",
            "source": "규칙 기반 매핑",
            "alternative_departments": matched_departments[1:] if len(matched_departments) > 1 else []
        }
    
    def _get_doctors_by_department(self, department: str, symptoms: List[str] = None) -> List[Dict[str, Any]]:
        """진료과별 의료진 목록 조회

        원칙:
        - DB 연결이 가능하면 "의사" 테이블에서 실제 의료진을 조회
        - 진료과 매칭 결과가 없으면 전체 의사 목록에서 추천
        - DB 불가하면 빈 리스트 반환
        """
        symptoms_text = ", ".join(symptoms) if symptoms else ""
        try:
            from main.tools.supabase_mcp_tool import SupabaseReadTool

            tool = SupabaseReadTool()

            raw = tool._run(table="의사", filters={"진료과": department})
            payload = json.loads(raw) if isinstance(raw, str) else raw

            if payload.get("success") and payload.get("data"):
                doctors: List[Dict[str, Any]] = []
                for row in payload.get("data", [])[:5]:
                    name = row.get("의료진명") or row.get("name")
                    if not name:
                        continue
                    reasoning = f"증상 '{symptoms_text}' → {department} 전문의" if symptoms_text else f"{department} 진료과 의료진"
                    doctors.append({
                        "name": name,
                        "department": row.get("진료과") or department,
                        "reasoning": reasoning
                    })
                if doctors:
                    return doctors

            print(f"⚠️ '{department}' 진료과에 해당하는 의료진 없음 → 전체 의사 목록 조회")
            raw_all = tool._run(table="의사", filters=None)
            payload_all = json.loads(raw_all) if isinstance(raw_all, str) else raw_all

            if payload_all.get("success") and payload_all.get("data"):
                doctors_all: List[Dict[str, Any]] = []
                for row in payload_all.get("data", [])[:5]:
                    name = row.get("의료진명") or row.get("name")
                    if not name:
                        continue
                    doc_dept = row.get("진료과", "")
                    reasoning = f"증상 '{symptoms_text}' 관련 의료진 ({doc_dept})" if symptoms_text else f"전체 의료진 ({doc_dept})"
                    doctors_all.append({
                        "name": name,
                        "department": doc_dept,
                        "reasoning": reasoning
                    })
                return doctors_all

        except Exception as e:
            print(f"⚠️ 의료진 DB 조회 실패: {e}")

        return []

# LangGraph 노드에서 사용할 수 있는 함수
def recommend_doctors_for_symptoms(symptoms: List[str], additional_info: str = "") -> Dict[str, Any]:
    """증상에 따른 의료진 추천 (LangGraph 노드용)"""
    agent = Agent3RAG()
    return agent.recommend_doctors(symptoms, additional_info)

def format_doctor_recommendation(result: Dict[str, Any]) -> str:
    """의료진 추천 결과를 사용자 친화적 형식으로 포맷팅"""
    if not result.get("success"):
        return f"❌ 의료진 추천 실패\n{result.get('message', '알 수 없는 오류가 발생했습니다.')}"
    
    recommended_doctors = result.get("recommended_doctors", [])
    department = result.get("department", "")
    confidence = result.get("confidence", 0)
    reasoning = result.get("reasoning", "")
    
    if not recommended_doctors:
        return f"📋 **추천 진료과**: {department}\n\n{reasoning}\n\n해당 진료과의 의료진 정보를 확인 중입니다.\n📞 추가 문의: 1599.0015"
    
    response = f"👨‍⚕️ **의료진 추천 결과**\n\n"
    response += f"📋 **추천 진료과**: {department}\n"
    response += f"🎯 **추천 근거**: {reasoning}\n"
    response += f"📊 **신뢰도**: {confidence:.1%}\n\n"

    response += "**추천 의료진:**\n"
    for i, doctor in enumerate(recommended_doctors[:3], 1):
        # 이 레포에서 추천 의료진 dict 스키마는 최소 {name, department, reasoning}를 보장한다.
        name = doctor.get('name', 'Unknown')
        dept = doctor.get('department', department or 'Unknown')
        why = doctor.get('reasoning', '')
        response += f"{i}. **{name}**\n"
        response += f"   • 진료과: {dept}\n"
        if why:
            response += f"   • 추천 근거: {why}\n"
        response += "\n"

    if len(recommended_doctors) > 3:
        response += f"... 외 {len(recommended_doctors) - 3}명의 의료진이 더 있습니다.\n\n"

    response += "📅 **다음 단계**: 예약을 원하시면 의료진을 선택하고 예약 정보를 알려주세요!\n"
    response += "📞 **추가 문의**: 1599.0015"

    return response
