from langchain.tools import tool


@tool
def calculate(expression: str) -> float:
    """计算数学表达式"""
    return eval(expression)