#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
nl_controller.py (STRICT JSON SCHEMA + oneOf)
自然语言 -> JSON skill 调用 -> 调用 arm_skills.py 执行

依赖：
  pip install openai python-dotenv
.env:
  OPENAI_API_KEY=sk-...
  OPENAI_MODEL=gpt-4o-mini
  DOBOT_IP=192.168.5.1
"""

import json
import os
from typing import Any, Dict, List

from dotenv import load_dotenv
load_dotenv()

from openai import OpenAI
from arm_skills import ArmSkills

MODEL = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
DOBOT_IP = os.environ.get("DOBOT_IP", "192.168.5.1")

SYSTEM_INSTRUCTIONS = """你是一个工业机械臂的动作规划器。
你只能输出符合给定 JSON Schema 的对象，不要输出任何额外文字。

你要把用户自然语言指令转换成下列 skill 调用之一：
- connect_and_enable: 连接并清错、请求TCP控制、使能
- get_pose: 读取当前位姿
- move_rel: base坐标系相对移动（forward/back/left/right/up/down + distance_cm）
- move_abs: 绝对位姿移动（pose6=[x,y,z,rx,ry,rz]）
- noop: 无法/不安全/不明确时

安全规则：
1) 单次相对移动的 |distance_cm| <= 20。若用户要求更大距离，请拆成多个 move_rel_step（steps 数组）。
2) 只支持 base 坐标系的相对移动；如果用户要求“沿工具朝向前进”，返回 noop 并说明。
3) 用户没说单位默认 cm。
4) 绝对位姿必须给全 6 个量。
5) 不明确/不安全就 noop。
"""

# ========== Strict schema（关键：用 oneOf，避免 required 冲突）==========
SCHEMA: Dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "oneOf": [
        # connect_and_enable
        {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "skill": {"const": "connect_and_enable"},
                "args": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {},
                    "required": [],
                },
                "reason": {"type": "string"},
            },
            "required": ["skill", "args", "reason"],
        },
        # get_pose
        {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "skill": {"const": "get_pose"},
                "args": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {},
                    "required": [],
                },
                "reason": {"type": "string"},
            },
            "required": ["skill", "args", "reason"],
        },
        # move_abs
        {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "skill": {"const": "move_abs"},
                "args": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "pose6": {
                            "type": "array",
                            "items": {"type": "number"},
                            "minItems": 6,
                            "maxItems": 6,
                        },
                        "timeout_s": {"type": "number"},
                    },
                    "required": ["pose6"],
                },
                "reason": {"type": "string"},
            },
            "required": ["skill", "args", "reason"],
        },
        # move_rel (single step, <=20cm)
        {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "skill": {"const": "move_rel"},
                "args": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "direction": {
                            "type": "string",
                            "enum": ["forward", "back", "left", "right", "up", "down"],
                        },
                        "distance_cm": {"type": "number"},
                        "timeout_s": {"type": "number"},
                    },
                    "required": ["direction", "distance_cm"],
                },
                "reason": {"type": "string"},
            },
            "required": ["skill", "args", "reason"],
        },
        # move_rel_steps (LLM 自动拆分多步)
        {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "skill": {"const": "move_rel_steps"},
                "args": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "steps": {
                            "type": "array",
                            "minItems": 1,
                            "items": {
                                "type": "object",
                                "additionalProperties": False,
                                "properties": {
                                    "direction": {
                                        "type": "string",
                                        "enum": ["forward", "back", "left", "right", "up", "down"],
                                    },
                                    "distance_cm": {"type": "number"},
                                },
                                "required": ["direction", "distance_cm"],
                            },
                        },
                        "timeout_s": {"type": "number"},
                    },
                    "required": ["steps"],
                },
                "reason": {"type": "string"},
            },
            "required": ["skill", "args", "reason"],
        },
        # noop
        {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "skill": {"const": "noop"},
                "args": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {},
                    "required": [],
                },
                "reason": {"type": "string"},
            },
            "required": ["skill", "args", "reason"],
        },
    ],
}


def call_llm_to_plan(client: OpenAI, user_text: str) -> Dict[str, Any]:
    resp = client.responses.create(
        model=MODEL,
        instructions=SYSTEM_INSTRUCTIONS,
        input=[{"role": "user", "content": user_text}],
        text={
            "format": {
                "type": "json_schema",
                "name": "robot_skill_call",
                "schema": SCHEMA,
                "strict": True,
            }
        },
    )
    return json.loads(resp.output_text)


def execute_plan(arm: ArmSkills, plan: Dict[str, Any]) -> Dict[str, Any]:
    skill = plan["skill"]
    args = plan.get("args", {}) or {}

    if skill == "connect_and_enable":
        return arm.connect_and_enable()

    if skill == "get_pose":
        return arm.get_pose()

    if skill == "move_abs":
        timeout_s = float(args.get("timeout_s", 60.0))
        return arm.move_abs(pose6=args["pose6"], timeout_s=timeout_s)

    if skill == "move_rel":
        timeout_s = float(args.get("timeout_s", 60.0))
        return arm.move_rel(direction=args["direction"], distance_cm=float(args["distance_cm"]), timeout_s=timeout_s)

    if skill == "move_rel_steps":
        timeout_s = float(args.get("timeout_s", 60.0))
        steps: List[Dict[str, Any]] = args["steps"]
        results = []
        for i, st in enumerate(steps, 1):
            r = arm.move_rel(direction=st["direction"], distance_cm=float(st["distance_cm"]), timeout_s=timeout_s)
            results.append({"step": i, "input": st, "result": r})
            if not r.get("ok"):
                return {"ok": False, "failed_step": i, "results": results}
        return {"ok": True, "results": results}

    # noop
    return {"ok": False, "noop": True, "reason": plan.get("reason", "")}


def main():
    client = OpenAI()
    arm = ArmSkills(ip=DOBOT_IP)

    print("自然语言控制已启动。例子：")
    print("  连接并使能")
    print("  读取当前位姿")
    print("  往前移动 5cm")
    print("  向上 1 厘米")
    print("  移动到 x=250 y=-200 z=280 rx=180 ry=0 rz=90")
    print("输入 quit 退出。\n")

    while True:
        try:
            user_text = input("你: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nbye")
            break

        if not user_text:
            continue
        if user_text.lower() in ("q", "quit", "exit"):
            break

        try:
            plan = call_llm_to_plan(client, user_text)
        except Exception as e:
            print("[LLM ERROR]", str(e), "\n")
            continue

        print("[PLAN]", json.dumps(plan, ensure_ascii=False, indent=2))

        try:
            result = execute_plan(arm, plan)
        except Exception as e:
            result = {"ok": False, "exception": str(e)}

        print("[RESULT]", json.dumps(result, ensure_ascii=False, indent=2), "\n")


if __name__ == "__main__":
    main()
