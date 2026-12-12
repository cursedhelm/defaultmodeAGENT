from .models import TodoOperationResult


def format_result(result: TodoOperationResult) -> str:
    lines = [result.message]
    todo = result.todo
    if todo is None:
        return lines[0]
    lines.append(f"**{todo.owner.display_name}**")
    lines.append(f"Goal: {todo.goal or '—'}")
    if todo.items:
        for index, item in enumerate(todo.items, 1):
            score = f" ({item.rank:.2f})" if item.rank is not None else ""
            lines.append(f"{index}. {item.text}{score}")
    else:
        lines.append("No todo items.")
    if result.ranking_degraded:
        lines.append("_Embedding ranking was unavailable; newest items were retained._")
    if result.candidates:
        lines.append("Candidates: " + "; ".join(item.text for item in result.candidates))
    return "\n".join(lines)

