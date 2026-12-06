"""Type natural-language pick-and-place commands beside the PyBullet viewer."""

from queue import Empty, Queue
from threading import Thread
import tkinter as tk
from tkinter import ttk

from agentic_grasp_stack.planner.agent import plan_instruction
from agentic_grasp_stack.sim.env import GraspEnv
from agentic_grasp_stack.workflow import execute_plan_in_scene


def run_simulation(commands: Queue[str | None], updates: Queue[tuple[str, str]]) -> None:
    """Own the simulator connection and run one instruction at a time."""
    env = GraspEnv(gui=True)

    def report(stage: str, data: dict) -> None:
        if stage in {"verification", "replan"}:
            updates.put(("progress", data["detail"]))

    try:
        env.connect()
        env.reset(randomize=False)
        updates.put(("ready", "Ready for an instruction."))
        while (instruction := commands.get()) is not None:
            try:
                plan = plan_instruction(instruction)
                for step in plan.steps:
                    updates.put(("progress", f"{step.expression} → ({step.place_x:g}, {step.place_y:g})"))
                execute_plan_in_scene(plan, env, report=report)
            except Exception as exc:
                updates.put(("ready", f"Stopped: {exc}"))
            else:
                updates.put(("ready", "Placement verified. Ready for another instruction."))
    except Exception as exc:
        updates.put(("closed", f"Could not start simulation: {exc}"))
    finally:
        env.close()


def main() -> None:
    root = tk.Tk()
    root.title("Panda instructions")
    root.minsize(520, 240)
    root.geometry("+20+20")

    panel = ttk.Frame(root, padding=16)
    panel.pack(fill="both", expand=True)
    ttk.Label(panel, text="Instruction").pack(anchor="w")

    instruction = tk.StringVar(value="Move the red block to x=0.55 meters, y=0.0 meters.")
    field = ttk.Entry(panel, textvariable=instruction)
    field.pack(fill="x", pady=(4, 8))

    commands: Queue[str | None] = Queue()
    updates: Queue[tuple[str, str]] = Queue()
    status = tk.StringVar(value="Opening the PyBullet viewer…")
    closing = False

    def submit(_event=None) -> None:
        text = instruction.get().strip()
        if closing or not text or button.instate(["disabled"]):
            return
        button.state(["disabled"])
        status.set("Planning…")
        commands.put(text)

    button = ttk.Button(panel, text="Run instruction", command=submit, state="disabled")
    button.pack(anchor="w")
    ttk.Label(panel, text="Each run uses the Claude API.").pack(anchor="w", pady=(6, 12))
    ttk.Label(panel, textvariable=status, wraplength=480).pack(anchor="w")
    field.bind("<Return>", submit)
    field.focus_set()

    worker = Thread(target=run_simulation, args=(commands, updates))
    worker.start()

    def refresh() -> None:
        while True:
            try:
                kind, message = updates.get_nowait()
            except Empty:
                break
            if not closing:
                status.set(message)
                if kind == "ready":
                    button.state(["!disabled"])
        if closing and not worker.is_alive():
            root.destroy()
        else:
            root.after(50, refresh)

    def close() -> None:
        nonlocal closing
        if closing:
            return
        closing = True
        button.state(["disabled"])
        status.set("Closing after the current instruction finishes…")
        commands.put(None)

    root.protocol("WM_DELETE_WINDOW", close)
    root.after(50, refresh)
    root.mainloop()


if __name__ == "__main__":
    main()
