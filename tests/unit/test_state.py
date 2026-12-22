from langchain_core.messages import HumanMessage

from agent_foundation.core.state import create_initial_state


def test_create_initial_state() -> None:

    state = create_initial_state([HumanMessage(content="测试任务")])

    assert state["status"] == "pending"
    assert state["iteration"] == 0
    assert state["error"] is None
    assert len(state["messages"]) == 1


def test_state_isolation() -> None:

    messages = [HumanMessage(content="测试任务")]

    state1 = create_initial_state(messages)
    state2 = create_initial_state(messages)

    state1["messages"].append(HumanMessage(content="新增消息"))

    assert len(state1["messages"]) == 2
    assert len(state2["messages"]) == 1
    assert len(messages) == 1
