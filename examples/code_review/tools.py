def get_frontend_diff() -> str:
    """获取前端代码变更。"""

    return """
export async function getUsers() {
    const response = await fetch('/api/users')
    return response.json()
}
"""


def get_backend_diff() -> str:
    """获取后端代码变更。"""

    return """
from fastapi import APIRouter
from app.crud.user import user_crud

router = APIRouter()

@router.get("/users")
async def get_users():
    return await user_crud.get_all()
"""


def get_frontend_rules() -> str:
    """获取前端架构规范。"""

    return """
1. 统一使用公共 HTTP Client。
2. API 请求不得重复封装。
3. 统一处理请求异常。
"""


def get_backend_rules() -> str:
    """获取后端架构规范。"""

    return """
1. API 层只能调用 Service 层。
2. Service 层负责业务逻辑。
3. CRUD 层负责数据库操作。
4. API 层禁止直接调用 CRUD 层。
"""


def get_security_rules() -> str:
    """获取安全审查规范。"""

    return """
1. 禁止硬编码密钥。
2. 检查敏感信息泄露。
3. 检查明确存在的注入风险。
4. 检查明确存在的权限控制问题。
5. 证据不足时不得编造安全漏洞。
"""
