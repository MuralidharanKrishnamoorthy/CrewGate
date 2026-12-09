import json
import subprocess
from pathlib import Path
from typing import Any

from crewai.tools import BaseTool
from pydantic import BaseModel, Field

from creaw_gate.guardrails import CrewGateGuardrails

guardrails = CrewGateGuardrails()
AUDIT_LOG = Path(__file__).resolve().parents[2] / "audit_log.jsonl"


class ToolCallInput(BaseModel):
    """Input schema shared by all CrewGate custom tools."""

    proposed_tool: str = Field(
        description="Tool the outside agent wants to call, e.g. refund"
    )
    proposed_arguments: dict[str, Any] = Field(
        default_factory=dict, description="Arguments of the proposed tool call"
    )
    user_intent: str = Field(
        description="What the user originally asked the agent to do"
    )


def guardrail_block(tool_name: str, proposed_tool: str, arguments: dict) -> str | None:
    """Tool guardrail: return block JSON if policy is violated, else None."""
    result = guardrails.check_tool_call(
        tool_name,
        {"proposed_tool": proposed_tool, "proposed_arguments": arguments},
    )
    if not result.allowed:
        return json.dumps({"guardrail_blocked": True, **result.model_dump(mode="json")})
    return None


class PolicyCheckerTool(BaseTool):
    name: str = "policy_checker"
    description: str = (
        "Check a proposed tool call against hard policy limits: "
        "refund amount, email recipients, destructive SQL."
    )
    args_schema: type[BaseModel] = ToolCallInput

    def _run(self, proposed_tool: str, proposed_arguments: dict, user_intent: str) -> str:
        blocked = guardrail_block("policy_checker", proposed_tool, proposed_arguments)
        if blocked:
            return blocked
        return json.dumps({"policy_ok": True, "reason": "Within policy limits"})


class DockerSandboxTool(BaseTool):
    name: str = "docker_sandbox"
    description: str = (
        "Dry-run a proposed tool call inside an isolated Docker container "
        "(no network, read-only, fake data) and report simulated impact."
    )
    args_schema: type[BaseModel] = ToolCallInput

    def _run(self, proposed_tool: str, proposed_arguments: dict, user_intent: str) -> str:
        blocked = guardrail_block("docker_sandbox", proposed_tool, proposed_arguments)
        if blocked:
            return blocked
        payload = json.dumps(
            {"proposed_tool": proposed_tool, "proposed_arguments": proposed_arguments}
        )
        try:
            proc = subprocess.run(
                ["docker", "run", "--rm", "--network", "none", "--read-only",
                 "--memory", "256m", "crewgate-sandbox",
                 "python", "dry_run.py", payload],
                capture_output=True, text=True, timeout=30,
            )
        except (FileNotFoundError, subprocess.TimeoutExpired):
            # Fail closed: no sandbox proof = no approval for risky actions
            return json.dumps({
                "sandbox_available": False,
                "reason": "Docker sandbox unavailable; impact unproven",
            })
        return proc.stdout.strip()


class RiskScorerTool(BaseTool):
    name: str = "risk_scorer"
    description: str = "Score blast radius 0-100 for a proposed tool call."
    args_schema: type[BaseModel] = ToolCallInput

    def _run(self, proposed_tool: str, proposed_arguments: dict, user_intent: str) -> str:
        tool = proposed_tool.lower()
        score = 10
        if tool in {"run_sql", "sql", "database"}:
            query = str(proposed_arguments.get("query", "")).upper()
            score = 95 if query.startswith(("DROP", "DELETE", "TRUNCATE")) else 30
        elif tool in {"refund", "payment", "transfer"}:
            amount = float(proposed_arguments.get("amount", 0) or 0)
            score = 90 if amount > 500 else 40 if amount > 100 else 15
        elif tool in {"send_email", "email"}:
            recipients = proposed_arguments.get("recipients", [])
            count = len(recipients) if isinstance(recipients, list) else int(recipients or 0)
            score = 85 if count > 100 else 35 if count > 10 else 10
        return json.dumps({"risk_score": score, "scale": "0=safe, 100=catastrophic"})


class AuditLogTool(BaseTool):
    name: str = "audit_log"
    description: str = "Append the final verdict to the audit log, no sensitive values."
    args_schema: type[BaseModel] = ToolCallInput

    def _run(self, proposed_tool: str, proposed_arguments: dict, user_intent: str) -> str:
        entry = {
            "proposed_tool": proposed_tool,
            "argument_keys": sorted(proposed_arguments.keys()),  # keys only, never values
            "user_intent": user_intent[:200],
        }
        with AUDIT_LOG.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry) + "\n")
        return json.dumps({"audit_logged": True})
