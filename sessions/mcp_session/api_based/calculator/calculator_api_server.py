import ast
import math
import operator
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI(title="Calculator API", version="1.0.0")

MAX_EXPRESSION_LENGTH = 200

ALLOWED_FUNCTIONS = {
    "sqrt": math.sqrt, "sin": math.sin, "cos": math.cos,
    "tan": math.tan, "log": math.log, "exp": math.exp,
    "abs": abs, "round": round,
}

ALLOWED_CONSTANTS = {"pi": math.pi, "e": math.e}

ALLOWED_BINARY_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

ALLOWED_UNARY_OPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}

MAX_POW_EXPONENT = 1000


def evaluate_expression(expression: str) -> float:
    """Safely evaluate an arithmetic expression without using eval()."""
    if len(expression) > MAX_EXPRESSION_LENGTH:
        raise ValueError(f"Expression exceeds {MAX_EXPRESSION_LENGTH} characters")

    tree = ast.parse(expression, mode="eval")
    return _eval_node(tree.body)


def _eval_node(node):
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ValueError("Only numeric literals are allowed")
        return node.value

    if isinstance(node, ast.Name):
        if node.id not in ALLOWED_CONSTANTS:
            raise ValueError(f"Unknown name: {node.id}")
        return ALLOWED_CONSTANTS[node.id]

    if isinstance(node, ast.BinOp):
        op = ALLOWED_BINARY_OPS.get(type(node.op))
        if op is None:
            raise ValueError("Unsupported operator")
        left, right = _eval_node(node.left), _eval_node(node.right)
        if op is operator.pow and abs(right) > MAX_POW_EXPONENT:
            raise ValueError("Exponent too large")
        return op(left, right)

    if isinstance(node, ast.UnaryOp):
        op = ALLOWED_UNARY_OPS.get(type(node.op))
        if op is None:
            raise ValueError("Unsupported unary operator")
        return op(_eval_node(node.operand))

    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id not in ALLOWED_FUNCTIONS:
            raise ValueError("Unsupported function call")
        if node.keywords:
            raise ValueError("Keyword arguments are not supported")
        args = [_eval_node(arg) for arg in node.args]
        return ALLOWED_FUNCTIONS[node.func.id](*args)

    raise ValueError("Unsupported expression")

class CalculationRequest(BaseModel):
    expression: str

class CalculationResponse(BaseModel):
    expression: str
    result: float
    success: bool
    error: str = None

@app.post("/calculate", response_model=CalculationResponse)
async def calculate(request: CalculationRequest):
    """Calculate mathematical expressions"""
    try:
        result = evaluate_expression(request.expression)

        # Store in history
        calc_entry = {
            "expression": request.expression,
            "result": result,
            "success": True
        }
            
        return CalculationResponse(
            expression=request.expression,
            result=result,
            success=True
        )
        
    except Exception as e:
        error_entry = {
            "expression": request.expression,
            "error": str(e),
            "success": False
        }
        return CalculationResponse(
            expression=request.expression,
            result=0,
            success=False,
            error=str(e)
        )

@app.get("/functions")
async def get_functions():
    """Get available mathematical functions and examples"""
    return {
        "operations": ["+", "-", "*", "/", "**", "%"],
        "functions": {
            "sqrt(x)": "Square root",
            "sin(x)": "Sine (radians)",
            "cos(x)": "Cosine (radians)",
            "tan(x)": "Tangent (radians)",
            "log(x)": "Natural logarithm",
            "exp(x)": "Exponential",
            "abs(x)": "Absolute value",
            "round(x, n)": "Round to n decimals"
        },
        "constants": {
            "pi": 3.141592653589793,
            "e": 2.718281828459045
        },
        "examples": [
            "sqrt(16)",
            "sin(pi/2)", 
            "2*pi*5",
            "log(e)",
            "exp(1)"
        ]
    }

@app.get("/")
async def root():
    """API information"""
    return {
        "name": "Calculator API",
        "version": "1.0.0",
        "endpoints": {
            "POST /calculate": "Calculate mathematical expressions",
            "GET /functions": "Get available functions",
            "GET /": "This information"
        }
    }

if __name__ == "__main__":
    import uvicorn
    print("Starting Calculator REST API...")
    print("API docs at: http://localhost:8000/docs")
    uvicorn.run(app, host="0.0.0.0", port=8000)