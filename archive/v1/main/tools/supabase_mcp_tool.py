#!/usr/bin/env python3
"""
Supabase MCP 도구 (LangChain MCP Adapters 사용)
"""
import os
import json
from typing import Dict, Any, List, Optional
from langchain_core.tools import BaseTool
from langchain_core.callbacks import CallbackManagerForToolRun
from supabase import create_client, Client
from dotenv import load_dotenv

# 환경 변수 로드
load_dotenv()

class SupabaseDirectTool(BaseTool):
    """직접 Supabase 클라이언트를 사용한 도구"""
    
    name: str = "supabase_direct"
    description: str = "직접 Supabase 클라이언트를 사용한 데이터베이스 작업"
    supabase_client: Optional[Client] = None
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._initialize_supabase_client()
    
    def _initialize_supabase_client(self):
        """Supabase 클라이언트 초기화"""
        try:
            # Supabase 설정
            supabase_url = os.getenv('SUPABASE_URL')
            # 로컬/프로덕션 배포 모두에서 쓰기 권한 문제(RLS 등)를 줄이기 위해
            # Service Role 키가 있으면 우선 사용하고, 없으면 ANON 키로 폴백한다.
            # ⚠️ Service Role 키는 반드시 서버/백엔드 환경에서만 사용해야 한다.
            supabase_key = os.getenv('SUPABASE_SERVICE_ROLE_KEY') or os.getenv('SUPABASE_ANON_KEY')
            
            if not supabase_url or not supabase_key:
                raise ValueError("Supabase 환경 변수가 설정되지 않았습니다.")
            
            # Supabase 클라이언트 초기화
            self.supabase_client = create_client(supabase_url, supabase_key)
            
            print(f"✅ Supabase 클라이언트 초기화 완료: {supabase_url}")
            
        except Exception as e:
            print(f"❌ Supabase 클라이언트 초기화 실패: {e}")
            self.supabase_client = None
    
    def _run(
        self,
        table: str = "예약정보",
        operation: str = "select",
        filters: Optional[Dict[str, Any]] = None,
        data: Optional[Dict[str, Any]] = None,
        run_manager: Optional[CallbackManagerForToolRun] = None
    ) -> str:
        """도구 실행"""
        try:
            if not self.supabase_client:
                return json.dumps({
                    "success": False,
                    "error": "Supabase 클라이언트가 초기화되지 않았습니다.",
                    "message": "Supabase 연결을 확인해주세요."
                })
            
            # Supabase 클라이언트로 직접 쿼리 실행
            if operation == "select":
                # SELECT 쿼리 실행
                query = self.supabase_client.table(table).select('*')
                if filters:
                    for key, value in filters.items():
                        query = query.eq(key, value)
                result = query.execute()
                
                return json.dumps({
                    "success": True,
                    "data": result.data,
                    "message": f"{table} 테이블에서 {len(result.data)}건의 데이터를 조회했습니다."
                })
            
            elif operation == "insert":
                # INSERT 쿼리 실행
                if not data:
                    return json.dumps({
                        "success": False,
                        "error": "삽입할 데이터가 제공되지 않았습니다.",
                        "message": "data 파라미터를 제공해주세요."
                    })
                
                result = self.supabase_client.table(table).insert(data).execute()
                
                return json.dumps({
                    "success": True,
                    "data": result.data,
                    "message": f"{table} 테이블에 데이터가 성공적으로 삽입되었습니다."
                })
            
            elif operation == "update":
                # UPDATE 쿼리 실행
                if not filters or not data:
                    return json.dumps({
                        "success": False,
                        "error": "필터 조건과 수정할 데이터가 필요합니다.",
                        "message": "filters와 data 파라미터를 제공해주세요."
                    })
                
                query = self.supabase_client.table(table).update(data)
                for key, value in filters.items():
                    query = query.eq(key, value)
                result = query.execute()
                
                return json.dumps({
                    "success": True,
                    "data": result.data,
                    "message": f"{table} 테이블의 데이터가 성공적으로 수정되었습니다."
                })
            
            elif operation == "delete":
                # DELETE 쿼리 실행
                if not filters:
                    return json.dumps({
                        "success": False,
                        "error": "삭제할 조건이 제공되지 않았습니다.",
                        "message": "filters 파라미터를 제공해주세요."
                    })
                
                query = self.supabase_client.table(table).delete()
                for key, value in filters.items():
                    query = query.eq(key, value)
                result = query.execute()
                
                return json.dumps({
                    "success": True,
                    "data": result.data,
                    "message": f"{table} 테이블에서 데이터가 성공적으로 삭제되었습니다."
                })
            
            else:
                return json.dumps({
                    "success": False,
                    "error": f"지원하지 않는 작업: {operation}",
                    "message": "select, insert, update, delete 중 하나를 선택해주세요."
                })
                
        except Exception as e:
            return json.dumps({
                "success": False,
                "error": str(e),
                "message": "Supabase 도구 실행 중 오류가 발생했습니다."
            })
    
    def get_available_operations(self) -> List[str]:
        """사용 가능한 작업 목록 반환"""
        if not self.supabase_client:
            return []
        
        try:
            # 사용 가능한 작업 목록 반환
            return ["select", "insert", "update", "delete"]
        except Exception as e:
            print(f"❌ 작업 목록 조회 실패: {e}")
            return []
    
    def test_connection(self) -> bool:
        """Supabase 연결 테스트"""
        try:
            if not self.supabase_client:
                return False
            
            # 간단한 테스트 요청 (테이블 조회)
            result = self.supabase_client.table('예약정보').select('*').limit(1).execute()
            return True  # 쿼리가 성공하면 연결됨
            
        except Exception as e:
            print(f"❌ Supabase 연결 테스트 실패: {e}")
            return False

# 직접 Supabase 클라이언트를 사용한 특화 도구들
class SupabaseReadTool(SupabaseDirectTool):
    """읽기 전용 도구"""
    name: str = "supabase_read_direct"
    description: str = "직접 Supabase 클라이언트를 사용한 데이터 조회 - 예약정보, 환자정보, 의사, 가용일정, 과거상태 테이블 조회"
    
    def _run(
        self,
        table: str = "예약정보",
        filters: Optional[Dict[str, Any]] = None,
        run_manager: Optional[CallbackManagerForToolRun] = None
    ) -> str:
        """데이터 조회"""
        return super()._run(
            table=table,
            operation="select",
            filters=filters,
            run_manager=run_manager
        )

class SupabaseCreateTool(SupabaseDirectTool):
    """생성 전용 도구"""
    name: str = "supabase_create_direct"
    description: str = "직접 Supabase 클라이언트를 사용한 데이터 생성 - 예약정보, 환자정보, 가용일정 테이블 생성"
    
    def _run(
        self,
        table: str = "예약정보",
        data: Dict[str, Any] = None,
        run_manager: Optional[CallbackManagerForToolRun] = None
    ) -> str:
        """데이터 생성"""
        if data is None:
            data = {}
        
        return super()._run(
            table=table,
            operation="insert",
            data=data,
            run_manager=run_manager
        )

class SupabaseUpdateTool(SupabaseDirectTool):
    """수정 전용 도구"""
    name: str = "supabase_update_direct"
    description: str = "직접 Supabase 클라이언트를 사용한 데이터 수정 - 예약정보, 환자정보, 가용일정 테이블 수정"
    
    def _run(
        self,
        table: str = "예약정보",
        filters: Optional[Dict[str, Any]] = None,
        data: Optional[Dict[str, Any]] = None,
        run_manager: Optional[CallbackManagerForToolRun] = None
    ) -> str:
        """데이터 수정"""
        return super()._run(
            table=table,
            operation="update",
            filters=filters,
            data=data,
            run_manager=run_manager
        )

class SupabaseDeleteTool(SupabaseDirectTool):
    """삭제 전용 도구"""
    name: str = "supabase_delete_direct"
    description: str = "직접 Supabase 클라이언트를 사용한 데이터 삭제 - 예약정보, 환자정보, 가용일정 테이블 삭제"
    
    def _run(
        self,
        table: str = "예약정보",
        filters: Optional[Dict[str, Any]] = None,
        run_manager: Optional[CallbackManagerForToolRun] = None
    ) -> str:
        """데이터 삭제"""
        return super()._run(
            table=table,
            operation="delete",
            filters=filters,
            run_manager=run_manager
        )

class SupabasePatientLookupTool(SupabaseDirectTool):
    """환자 조회 전용 도구"""
    name: str = "supabase_patient_lookup"
    description: str = "전화번호로 환자정보에서 환자ID 조회 - 예약 전 환자 확인용"
    
    def _run(
        self,
        phone_number: str = "",
        patient_name: str = "",
        run_manager: Optional[CallbackManagerForToolRun] = None
    ) -> str:
        """전화번호로 환자 조회"""
        try:
            if not self.supabase_client:
                return json.dumps({
                    "success": False,
                    "error": "Supabase 클라이언트가 초기화되지 않았습니다.",
                    "message": "Supabase 연결을 확인해주세요."
                })
            
            # 전화번호로 환자 조회
            if phone_number:
                result = self.supabase_client.table("환자정보").select("*").eq("전화번호", phone_number).execute()
            elif patient_name:
                result = self.supabase_client.table("환자정보").select("*").eq("이름", patient_name).execute()
            else:
                return json.dumps({
                    "success": False,
                    "error": "전화번호 또는 환자명이 필요합니다.",
                    "message": "phone_number 또는 patient_name을 제공해주세요."
                })
            
            return json.dumps({
                "success": True,
                "data": result.data,
                "message": f"환자 조회 완료: {len(result.data)}건"
            })
            
        except Exception as e:
            return json.dumps({
                "success": False,
                "error": str(e),
                "message": "환자 조회 중 오류가 발생했습니다."
            })

class SupabaseDoctorLookupTool(SupabaseDirectTool):
    """의사 조회 전용 도구"""
    name: str = "supabase_doctor_lookup"
    description: str = "의료진명으로 의사 테이블에서 DocID 조회 - 예약 일정 조회용"
    
    def _run(
        self,
        doctor_name: str = "",
        run_manager: Optional[CallbackManagerForToolRun] = None
    ) -> str:
        """의료진명으로 의사 조회"""
        try:
            if not self.supabase_client:
                return json.dumps({
                    "success": False,
                    "error": "Supabase 클라이언트가 초기화되지 않았습니다.",
                    "message": "Supabase 연결을 확인해주세요."
                })
            
            if not doctor_name:
                return json.dumps({
                    "success": False,
                    "error": "의료진명이 필요합니다.",
                    "message": "doctor_name을 제공해주세요."
                })
            
            # 의료진명으로 의사 조회
            result = self.supabase_client.table("의사").select("*").eq("의료진명", doctor_name).execute()
            
            return json.dumps({
                "success": True,
                "data": result.data,
                "message": f"의사 조회 완료: {len(result.data)}건"
            })
            
        except Exception as e:
            return json.dumps({
                "success": False,
                "error": str(e),
                "message": "의사 조회 중 오류가 발생했습니다."
            })

class SupabaseScheduleLookupTool(SupabaseDirectTool):
    """가용일정 조회 전용 도구"""
    name: str = "supabase_schedule_lookup"
    description: str = "DocID로 가용일정에서 예약 가능한 일정 조회"
    
    def _run(
        self,
        doc_id: int = 0,
        limit: int = 10,
        run_manager: Optional[CallbackManagerForToolRun] = None
    ) -> str:
        """DocID로 가용일정 조회"""
        try:
            if not self.supabase_client:
                return json.dumps({
                    "success": False,
                    "error": "Supabase 클라이언트가 초기화되지 않았습니다.",
                    "message": "Supabase 연결을 확인해주세요."
                })
            
            if not doc_id:
                return json.dumps({
                    "success": False,
                    "error": "DocID가 필요합니다.",
                    "message": "doc_id를 제공해주세요."
                })
            
            # DocID로 가용일정 조회 (예약 가능한 것만)
            result = self.supabase_client.table("가용일정").select("*").eq("DocID_응급실포함", doc_id).eq("예약가능여부", "Y").limit(limit).execute()
            
            return json.dumps({
                "success": True,
                "data": result.data,
                "message": f"가용일정 조회 완료: {len(result.data)}건"
            })
            
        except Exception as e:
            return json.dumps({
                "success": False,
                "error": str(e),
                "message": "가용일정 조회 중 오류가 발생했습니다."
            })

# 도구 팩토리 함수
def create_supabase_direct_tools() -> List[BaseTool]:
    """직접 Supabase 클라이언트를 사용한 도구들 생성"""
    tools = []
    
    try:
        # 기본 도구
        tools.append(SupabaseDirectTool())
        
        # 특화 도구들
        tools.append(SupabaseReadTool())
        tools.append(SupabaseCreateTool())
        tools.append(SupabaseUpdateTool())
        tools.append(SupabaseDeleteTool())
        tools.append(SupabasePatientLookupTool())
        tools.append(SupabaseDoctorLookupTool())
        tools.append(SupabaseScheduleLookupTool())
        
        print(f"✅ 직접 Supabase 도구 {len(tools)}개 생성 완료")
        
    except Exception as e:
        print(f"❌ 직접 Supabase 도구 생성 실패: {e}")
    
    return tools


# -----------------------------------------------------------------------------
# Backward-compat alias
# 일부 테스트/예제 코드에서 과거 이름(create_supabase_langchain_mcp_tools)을 호출하고 있어
# NameError가 발생한다. 기존 구조를 유지하면서도 실행 가능성을 보장하기 위해 alias를 제공한다.
# -----------------------------------------------------------------------------
def create_supabase_langchain_mcp_tools() -> List[BaseTool]:
    """(호환성) create_supabase_direct_tools의 별칭"""
    return create_supabase_direct_tools()

def get_supabase_tools_for_binding() -> List[BaseTool]:
    """bind_tools용 Supabase 도구들 반환 (중복 제거)"""
    tools = []
    
    try:
        # 특화 도구들만 반환 (기본 도구 제외)
        tools.extend([
            SupabaseReadTool(),
            SupabaseCreateTool(),
            SupabaseUpdateTool(),
            SupabaseDeleteTool(),
            SupabasePatientLookupTool(),
            SupabaseDoctorLookupTool(),
            SupabaseScheduleLookupTool()
        ])
        
        print(f"✅ bind_tools용 Supabase 도구 {len(tools)}개 준비 완료")
        
    except Exception as e:
        print(f"❌ bind_tools용 도구 생성 실패: {e}")
    
    return tools

# 테스트 함수
def test_langchain_mcp_tools():
    """SupabaseDirectTool 기반 도구 스모크 테스트

    - 로컬(터미널 데모) / 외부 서버 Supabase 모두에서 동작하도록 설계
    - 현재 구현은 MCP 서버가 아니라 Supabase Python client를 직접 사용한다.
    - 목적: 환경변수/권한 문제로 인해 select/insert/update가 즉시 실패하는지 빠르게 점검
    """
    print("🧪 Supabase 도구 스모크 테스트")
    print("=" * 50)

    tools = create_supabase_direct_tools()
    if not tools:
        print("❌ 도구 생성 실패")
        return

    base_tool = tools[0]
    print(f"✅ 기본 도구: {base_tool.name}")

    # 연결 테스트
    if not base_tool.test_connection():
        print("❌ Supabase 연결 실패")
        print("  - SUPABASE_URL, SUPABASE_SERVICE_ROLE_KEY(권장) 또는 SUPABASE_ANON_KEY를 확인하세요.")
        return
    print("✅ Supabase 연결 성공")

    # 지원 작업 확인
    try:
        ops = base_tool.get_available_operations()
        print(f"📋 지원 작업: {ops}")
    except Exception as e:
        print(f"⚠️ 작업 목록 조회 실패: {e}")

    # 간단 조회 테스트 (예약정보)
    try:
        read_tool = SupabaseReadTool()
        payload = json.loads(read_tool._run(table="예약정보", filters=None))
        if payload.get("success"):
            n = len(payload.get("data") or [])
            print(f"✅ 예약정보 조회 성공: {n}건")
        else:
            print(f"⚠️ 예약정보 조회 실패: {payload.get('error')}")
    except Exception as e:
        print(f"⚠️ 예약정보 조회 테스트 오류: {e}")

    print("🎉 테스트 완료")


if __name__ == "__main__":
    test_langchain_mcp_tools()
