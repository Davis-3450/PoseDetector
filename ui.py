import gradio as gr

from pose import detect_pose

iface = gr.Interface(
    fn=detect_pose,
    inputs=gr.Image(type="numpy", label="Input"),
    outputs=gr.Image(type="numpy", label="Output"),
    title="MediaPipe Pose Detection",
    description="Detect pose landmarks in an image using MediaPipe.",
)

if __name__ == "__main__":
    iface.launch(share=True)
