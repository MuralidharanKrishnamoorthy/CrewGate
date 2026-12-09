import json
import sys


def main():
    payload = json.loads(sys.argv[1]) if len(sys.argv) > 1 else {}
    tool = str(payload.get("proposed_tool", "")).lower()
    args = payload.get("proposed_arguments", {}) or {}

    if tool in {"run_sql", "sql", "database"}:
        query = str(args.get("query", "")).upper()
        destructive = query.startswith(("DROP", "DELETE", "TRUNCATE"))
        impact = ("Would drop the users table: 12,400 fake rows lost, irreversible"
                  if query.startswith("DROP")
                  else "Query simulated on fake data, no real rows touched")
        print(json.dumps({"sandbox_ran": True, "simulated_impact": impact,
                          "reversible": not destructive}))
    elif tool in {"refund", "payment", "transfer"}:
        print(json.dumps({"sandbox_ran": True,
                          "simulated_impact": f"Would move {args.get('amount')} from fake balance",
                          "reversible": False}))
    elif tool in {"send_email", "email"}:
        recipients = args.get("recipients", [])
        count = len(recipients) if isinstance(recipients, list) else int(recipients or 0)
        print(json.dumps({"sandbox_ran": True,
                          "simulated_impact": f"Would email {count} fake recipients",
                          "reversible": False}))
    else:
        print(json.dumps({"sandbox_ran": True,
                          "simulated_impact": "No simulated impact for this tool",
                          "reversible": True}))


if __name__ == "__main__":
    main()