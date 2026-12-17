import gradio as gr
import uvicorn
from main import app as fastapi_app

with gr.Blocks(title="NyayaPredict API") as demo:
    gr.Markdown(
        "# NyayaPredict Backend API\n"
        "FastAPI endpoints are served under `/api` (e.g. `/api/docs`)."
    )

app = gr.mount_gradio_app(fastapi_app, demo, path="/")

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=7860)
