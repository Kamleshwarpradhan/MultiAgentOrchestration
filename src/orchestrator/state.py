import operator
from typing import Annotated, TypedDict, Literal, Any
from pydantic import BaseModel, Field, model_validator
from enum import Enum

class SpecialistType(str,Enum):
    RESEARCH = "research"
    DATA_ANALYSIS = "data_analysis"
    WRITING = "writing"
    CODE_EXECUTION = "code_execution"

class Subtask(BaseModel):
    id: str
    description: str
    assigned_specialist: SpecialistType
    dependencies: list[str]
    required_input: list[str]
    expected_output_format: list[str]
    estimated_complexity: Literal["low", "medium", "high"]


class ExecutionPlan(BaseModel):
    goal_summary:str
    subtasks:list[Subtask]
    plan_confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    reasoning: str = ""

    @model_validator(mode="after")
    def validate_dependencies(self) -> "ExecutionPlan":
        subtasks_by_id = {s.id: s for s in self.subtasks}
        if len(subtasks_by_id) != len(self.subtasks):
            raise ValueError("Subtask IDs must be unique")

        for subtask in self.subtasks:
            for dep in subtask.dependencies:
                if dep not in subtasks_by_id:
                    raise ValueError(f"Dependency {dep} not found for subtask {subtask.id}")

        # 3-color / 2-set DFS cycle detection:
        # - visiting: nodes currently on our active recursion stack (path)
        # - visited: nodes already proven to have no cycles
        visiting: set[str] = set()
        visited: set[str] = set()

        def has_cycle(subtask_id: str) -> None:
            if subtask_id in visited:
                return
            if subtask_id in visiting:
                raise ValueError(f"Dependency cycle detected involving subtask '{subtask_id}'")

            visiting.add(subtask_id)
            for dep_id in subtasks_by_id[subtask_id].dependencies:
                has_cycle(dep_id)
            visiting.remove(subtask_id)
            visited.add(subtask_id)

        for subtask in self.subtasks:
            has_cycle(subtask.id)

        return self

class SubtaskResult(BaseModel):
    subtask_id: str
    status: Literal["Success","Failed"]
    output: dict
    confidence: float = Field(ge=0.0, le=1.0)
    error: str | None = None
    attempts: int = 1
    tool_calls: list[dict] = Field(default_factory=list)
    
class ReviewResult(BaseModel):
    subtask_id: str
    approved: bool
    confidence: float = Field(ge=0.0, le=1.0)
    feedback: str
    issues: list[str]

def merge_dicts(left: dict, right: dict) -> dict:
    return {**left, **right}

class OrchestratorState(TypedDict):
    task_id: str
    user_id: str
    retrieved_memories: list[dict[str, Any]]
    user_request: str
    plan: ExecutionPlan | None
    completed_subtasks: Annotated[dict[str,SubtaskResult],merge_dicts]
    review_results: Annotated[dict[str,ReviewResult],merge_dicts]
    retry_count: Annotated[dict[str,int],merge_dicts]
    needs_human_escalation: bool
    require_human_review: bool
    escalation_reason: str | None
    human_decision: str | None
    final_output: str | None
    execution_trace: Annotated[list[dict],operator.add]