import gradio as gr
from inference import run_episode

def run_task(task):
    try:
        result = run_episode(task)
        return str(result)
    except Exception as e:
        return f"Error: {str(e)}"

iface = gr.Interface(
    fn=run_task,
    inputs=gr.Dropdown(
        choices=["easy_triage", "medium_triage", "hard_triage"],
        label="Select Triage Difficulty"
    ),
    outputs=gr.Textbox(label="Result"),
    title="Medical Triage Simulator",
    description="Run medical triage benchmark tasks"
)

if __name__ == "__main__":
    iface.launch(server_name="0.0.0.0", server_port=7860)