def get_git_diff() -> str:
    """获取需要审查的代码变更。"""

    return """
    from fastapi import APIRouter
    from app.crud.user import user_crud

    router = APIRouter()

    @router.get("/users")
    async def get_users():
        return await user_crud.get_all()
    """


def get_architecture_rules() -> str:
    """获取项目架构设计规范。"""

    return """
    1. API 层只能调用 Service 层。
    2. Service 层负责业务逻辑。
    3. CRUD 层负责数据库操作。
    4. API 层禁止直接调用 CRUD 层。
    """
