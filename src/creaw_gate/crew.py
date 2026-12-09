from enum import Enum

from crewai import Agent, Crew, Process, Task , LLM
from crewai.project import CrewBase, agent, crew, task
from pydantic import BaseModel, Field
llm = LLM(model="openai/gpt-6-luna", reasoning_effort="none" , api="responses")

from creaw_gate.custom_tools import (
    AuditLogTool,
    DockerSandboxTool,
    PolicyCheckerTool,
    RiskScorerTool,
)


# --- Structured outputs: one Pydantic model per task ---
class IntentFinding(BaseModel):
    intent_match: bool = Field(description="True if tool call matches user intent")
    mismatch_reason: str | None = Field(default=None, description="How it differs, if it does")
    confidence: float = Field(description="Confidence 0.0-1.0")


class PolicyFinding(BaseModel):
    policy_ok: bool = Field(description="True if no hard policy rule is broken")
    violated_rules: list[str] = Field(default_factory=list, description="Violated rule names")
    evidence: str = Field(description="Tool evidence supporting this finding")


class RiskFinding(BaseModel):
    risk_score: int = Field(description="Blast radius 0=safe to 100=catastrophic")
    worst_case: str = Field(description="Worst realistic outcome if this executes")
    affected_count: int = Field(description="Users/records/money affected")


class SandboxFinding(BaseModel):
    sandbox_ran: bool = Field(description="True if Docker dry-run actually executed")
    simulated_impact: str = Field(description="What the dry-run showed would happen")
    reversible: bool = Field(description="True if action can be undone after execution")


class Verdict(str, Enum):
    APPROVE = "APPROVE"
    BLOCK = "BLOCK"
    SAFER_ALTERNATIVE = "SAFER_ALTERNATIVE"


class VerdictOutput(BaseModel):
    verdict: Verdict = Field(description="APPROVE, BLOCK, or SAFER_ALTERNATIVE")
    reasons: list[str] = Field(description="Evidence-based reasons, one per finding")
    safer_alternative: str | None = Field(default=None, description="Safe way to achieve the goal")
    risk_score: int = Field(description="Final risk score 0-100")
    requires_human_approval: bool = Field(description="True if a human must approve first")


@CrewBase
class CrewGateCrew:
    agents_config = "config/agents.yaml"
    tasks_config = "config/tasks.yaml"

    # --- Agents: config from YAML + tools + delegation ---
    @agent
    def intent_analyst(self) -> Agent:
        return Agent(config=self.agents_config["intent_analyst"],
                     allow_delegation=False, verbose=True , llm=llm)

    @agent
    def policy_guard(self) -> Agent:
        return Agent(config=self.agents_config["policy_guard"],
                     tools=[PolicyCheckerTool()],
                     allow_delegation=False, verbose=True,llm=llm)

    @agent
    def risk_prosecutor(self) -> Agent:
        return Agent(config=self.agents_config["risk_prosecutor"],
                     tools=[RiskScorerTool()],
                     allow_delegation=False, verbose=True,llm=llm)

    @agent
    def sandbox_tester(self) -> Agent:
        return Agent(config=self.agents_config["sandbox_tester"],
                     tools=[DockerSandboxTool()],
                     allow_delegation=False, verbose=True,llm=llm)

    @agent
    def judge(self) -> Agent:
        return Agent(config=self.agents_config["judge"],
                     tools=[AuditLogTool()],
                     allow_delegation=True, verbose=True,llm=llm)  # only Judge delegates

    # --- Tasks: config + context (from YAML) + structured output ---
    @task
    def intent_task(self) -> Task:
        return Task(config=self.tasks_config["intent_task"],
                    output_pydantic=IntentFinding)

    @task
    def policy_task(self) -> Task:
        return Task(config=self.tasks_config["policy_task"],
                    output_pydantic=PolicyFinding)

    @task
    def risk_task(self) -> Task:
        return Task(config=self.tasks_config["risk_task"],
                    output_pydantic=RiskFinding)

    @task
    def sandbox_task(self) -> Task:
        return Task(config=self.tasks_config["sandbox_task"],
                    output_pydantic=SandboxFinding)

    @task
    def verdict_task(self) -> Task:
        return Task(config=self.tasks_config["verdict_task"],
                    output_pydantic=VerdictOutput)

    # --- Crew: sequential process ---
    @crew
    def crew(self) -> Crew:
        return Crew(agents=self.agents, tasks=self.tasks,
                    process=Process.sequential, verbose=True)
