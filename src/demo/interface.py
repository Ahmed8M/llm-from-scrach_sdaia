import os, sys, json, torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from src.model.transformer import GPTModel, generate
from src.tokenizer.bpe_tokenizer import BPETokenizerArabic
from src.training.finetune import format_input

try:
    import gradio as gr
except ImportError:
    print("Please install gradio: pip install gradio")
    sys.exit(1)


def load_model(cfg_path, model_path, tok_path):
    tok = BPETokenizerArabic()
    tok.load(tok_path)
    with open(cfg_path) as f:
        cfg = json.load(f)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m = GPTModel(cfg)
    m.load_state_dict(torch.load(model_path, map_location=device))
    m.to(device)
    m.eval()
    return m, tok, cfg, device


def create_demo():
    cfg_p = "checkpoints/pretrained/config.json"
    tok_p = "checkpoints/tokenizer.json"

    pt_model, tok, cfg, dev = load_model(
        cfg_p, "checkpoints/pretrained/model.pth", tok_p
    )

    ft_path = "checkpoints/finetuned/model_sft.pth"
    ft_model = None
    if os.path.exists(ft_path):
        ft_model, _, _, _ = load_model(cfg_p, ft_path, tok_p)

    eos = tok.special_tokens.get("<|endoftext|>")

    def gen_pt(prompt, max_t=100, temp=0.7):
        ids = torch.tensor(tok.encode(prompt)).unsqueeze(0).to(dev)
        out = generate(pt_model, ids, int(max_t), cfg["context_length"],
                       float(temp), 40, eos)
        return tok.decode(out.squeeze(0).tolist())

    def gen_ft(instr, inp="", max_t=128, temp=0.7):
        if not ft_model:
            return "Fine-tuned model not found."
        entry = {"instruction": instr, "input": inp}
        fmt = format_input(entry)
        ids = torch.tensor(tok.encode(fmt)).unsqueeze(0).to(dev)
        out = generate(ft_model, ids, int(max_t), cfg["context_length"],
                       float(temp), 40, eos)
        full = tok.decode(out.squeeze(0).tolist())
        return full[len(fmt):].replace("### Response:", "").strip()

    with gr.Blocks(
        title="Arabic Poetry GPT",
        theme=gr.themes.Soft(primary_hue="amber", secondary_hue="orange"),
        css="""
        .gradio-container { max-width: 800px !important; }
        .poem-output textarea { font-size: 1.15em !important; line-height: 2 !important; direction: rtl !important; }
        .poem-input textarea { direction: rtl !important; }
        .header-row { text-align: center; margin-bottom: 0.5em; }
        """
    ) as demo:
        gr.Markdown(
            "# Arabic Poetry GPT \n"
            "A decoder-only Transformer trained from scratch on the "
            "**Arabic Poem Comprehensive Dataset (APCD)** — 1.8 M verses spanning "
            "pre-Islamic to Abbasid poetry.\n\n"
            "*Built by Ahmed Alkuraydis — Based on Raschka, "
            "Build a Large Language Model (From Scratch)*"
        )

        with gr.Tab("Poetry Completion"):
            gr.Markdown("Type the opening of a verse and let the model continue it.")
            p_in = gr.Textbox(
                label="Opening verse",
                placeholder="يا ليل الصبّ متى غده ...",
                lines=2,
                elem_classes=["poem-input"],
            )
            with gr.Row():
                mt1 = gr.Slider(10, 200, value=100, step=10, label="Max Tokens")
                t1 = gr.Slider(0.0, 1.5, value=0.7, step=0.1, label="Temperature")
            b1 = gr.Button("Generate Poetry", variant="primary")
            o1 = gr.Textbox(label="Generated Poetry", lines=6, elem_classes=["poem-output"])
            b1.click(gen_pt, [p_in, mt1, t1], o1)

            gr.Examples(
                examples=[
                    ["قفا نبك من ذكرى حبيب ومنزل"],
                    ["يا ليلة طال فيها السهد والارق"],
                    ["الا ليت شعري هل ابيتن ليلة"],
                ],
                inputs=p_in,
                label="Example prompts",
            )

        with gr.Tab("Poetry Generation (Instruction)"):
            gr.Markdown(
                "Give the model a poetry instruction"
            )
            ins = gr.Textbox(
                label="Instruction",
                placeholder="اكتب أبياتاً عن الشوق على بحر الطويل.",
                lines=2,
                elem_classes=["poem-input"],
            )
            ctx = gr.Textbox(
                label="Input (optional — e.g. opening verse to complete)",
                placeholder="",
                lines=2,
                elem_classes=["poem-input"],
            )
            with gr.Row():
                mt2 = gr.Slider(10, 200, value=128, step=10, label="Max Tokens")
                t2 = gr.Slider(0.0, 1.5, value=0.7, step=0.1, label="Temperature")
            b2 = gr.Button("Generate Poetry", variant="primary")
            o2 = gr.Textbox(label="Generated Poetry", lines=6, elem_classes=["poem-output"])
            b2.click(gen_ft, [ins, ctx, mt2, t2], o2)

            gr.Examples(
                examples=[
                    ["اكتب أبياتاً من الشعر العربي عن الحب.", ""],
                    ["اكتب أبياتاً من الشعر العربي عن الهجر.", ""],
                    ["اكتب أبياتاً من الشعر العربي عن الحزن.", ""],
                ],
                inputs=[ins, ctx],
                label="Example instructions",
            )


    return demo
