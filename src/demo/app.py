import os, sys, json, torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from src.demo.interface import create_demo

if __name__ == "__main__":
    demo = create_demo()
    demo.launch(share=True, server_name="127.0.0.1", server_port=7860)
∂