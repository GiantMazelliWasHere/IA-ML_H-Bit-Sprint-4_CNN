"""Gera docs/RELATORIO.pdf com os dois experimentos (Olivetti e HACER)."""
from __future__ import annotations

import json
import re
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"
DOCS = ROOT / "docs"


def load_metrics(name: str) -> dict:
    p = OUTPUTS / name / "metrics.json"
    if not p.exists():
        raise FileNotFoundError(
            f"{p} nao encontrado. Rode os treinos antes:\n"
            "  python -m src.train --mode demo  --output-dir outputs/olivetti\n"
            "  python -m src.train --mode hacer --output-dir outputs/hacer ...")
    return json.loads(p.read_text(encoding="utf-8"))


def styled(text: str, style) -> Paragraph:
    inline = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    inline = re.sub(r"`([^`]+)`", r'<font face="Courier">\1</font>', inline)
    return Paragraph(inline, style)


def header_table(rows, col_widths, header_color="#264653"):
    t = Table(rows, colWidths=col_widths)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(header_color)),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.whitesmoke]),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("GRID", (0, 0), (-1, -1), 0.25, colors.grey),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))
    return t


def build_document(pdf_path: Path) -> None:
    oli = load_metrics("olivetti")
    hac = load_metrics("hacer")

    doc = SimpleDocTemplate(
        str(pdf_path),
        pagesize=A4,
        leftMargin=2 * cm, rightMargin=2 * cm,
        topMargin=2 * cm, bottomMargin=2 * cm,
        title="Relatorio Sprint 4 - CNN Care Plus",
        author="Grupo H-Bit / FIAP",
    )
    base = getSampleStyleSheet()
    body = ParagraphStyle("Body", parent=base["BodyText"], fontName="Helvetica",
                          fontSize=10, leading=14, alignment=TA_LEFT, spaceAfter=6)
    small = ParagraphStyle("Small", parent=base["BodyText"], fontName="Helvetica",
                           fontSize=8.5, leading=11)

    story = []

    # ----- Capa -----
    story.append(Paragraph("Relatorio - Sprint 4 (IA &amp; ML)", base["Title"]))
    story.append(Paragraph("Reconhecimento Facial com CNN para a Care Plus",
                           base["Heading2"]))
    story.append(Spacer(1, 0.4 * cm))

    cover = [
        ["Disciplina", "Inteligencia Artificial e Machine Learning"],
        ["Curso", "Engenharia de Software - FIAP"],
        ["Sprint", "4 - CNN para imagens/video"],
        ["Cliente parceiro", "Care Plus (saude e planos medicos)"],
        ["Grupo", "H-Bit"],
        ["Repositorio", "github.com/GiantMazelliWasHere/IA-ML_H-Bit-Sprint-4_CNN"],
    ]
    t = Table(cover, colWidths=[4 * cm, 12 * cm])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, -1), colors.lightgrey),
        ("FONTNAME", (0, 0), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("ROWBACKGROUNDS", (1, 0), (-1, -1), [colors.white, colors.whitesmoke]),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("GRID", (0, 0), (-1, -1), 0.25, colors.grey),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
    ]))
    story.append(t)
    story.append(Spacer(1, 0.5 * cm))
    story.append(styled(
        "<i>Alinhamento tecnico: o titulo da sprint menciona MLP, mas o requisito "
        "do professor exige CNN aplicada a imagens/video. Toda a solucao foi "
        "implementada como CNN em PyTorch.</i>", small))

    story.append(PageBreak())

    # ----- Integrantes (em destaque, sem numero, antes da secao 1) -----
    int_title = ParagraphStyle(
        "IntTitle", parent=base["Heading1"], fontSize=20, leading=24,
        textColor=colors.HexColor("#264653"), spaceAfter=10,
    )
    story.append(Paragraph("Integrantes &mdash; Grupo H-Bit", int_title))
    story.append(styled(
        "<i>Engenharia de Software - FIAP</i>", body))
    story.append(Spacer(1, 0.3 * cm))
    integrantes = [
        ["Nome"],
        ["Edson Leonardo Pacheco Navia"],
        ["Eduardo Mazelli"],
        ["Lucas Masaki Nagahama"],
        ["Joseh Gabriel Trimboli Agra"],
        ["Pedro Henrique de Assumcao Lima"],
    ]
    int_table = Table(integrantes, colWidths=[14 * cm])
    int_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#264653")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTNAME", (0, 1), (-1, -1), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, 0), 11),
        ("FONTSIZE", (0, 1), (-1, -1), 11),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.whitesmoke, colors.white]),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#264653")),
        ("LEFTPADDING", (0, 0), (-1, -1), 10),
        ("RIGHTPADDING", (0, 0), (-1, -1), 10),
        ("TOPPADDING", (0, 0), (-1, -1), 7),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
    ]))
    story.append(int_table)
    story.append(Spacer(1, 0.6 * cm))

    # ----- 1. Problema -----
    story.append(Paragraph("1. Problema", base["Heading1"]))
    story.append(styled(
        "A Care Plus opera telemedicina e auto-atendimento em quiosques. "
        "A identificacao do beneficiario depende de CPF + carteirinha digitados "
        "manualmente, o que gera fraudes, atrito (especialmente para idosos) e "
        "tempo perdido em validacao manual. A analise da expressao emocional "
        "durante teleconsulta tambem apoia a avaliacao do bem-estar mental do "
        "paciente.", body))

    # ----- 2. O que a IA faz -----
    story.append(Paragraph("2. O que a IA faz", base["Heading1"]))
    story.append(styled(
        "Foram entregues <b>duas frentes</b> de CNN:", body))
    frentes = [
        ["#", "Tarefa", "Saida"],
        ["1", "Reconhecer (identificar) o beneficiario entre N identidades",
         "Identidade prevista (0..N-1)"],
        ["2", "Classificar a emocao facial do paciente",
         "Emocao prevista (angry/disgust/happy/neutral/sad)"],
    ]
    story.append(header_table(frentes, [0.8 * cm, 8.4 * cm, 6.8 * cm]))
    story.append(Spacer(1, 0.3 * cm))
    story.append(styled(
        "Frente 1 usa <b>FaceCNN</b> propria; Frente 2 usa "
        "<b>ResNet18 pre-treinada em ImageNet</b> com fine-tuning (transfer learning).",
        body))

    # ----- 3. Dados -----
    story.append(Paragraph("3. Dados", base["Heading1"]))
    story.append(Paragraph("Datasets", base["Heading2"]))
    ds = [
        ["#", "Frente", "Dataset", "Origem", "Imagens", "Classes"],
        ["1", "Identidade", "Olivetti Faces", "sklearn (ORL 1992-94)", "400", "40"],
        ["2", "Emocao", "HACER", "Kaggle siwarammar/hacer-...", "479", "5"],
    ]
    story.append(header_table(ds, [0.7 * cm, 2.2 * cm, 3 * cm, 5 * cm, 2 * cm, 1.6 * cm]))
    story.append(Spacer(1, 0.2 * cm))
    story.append(styled(
        "O <b>HACER</b> (opcao 5 da sprint) foi escolhido por unir face e "
        "emocao - alinhado a saude/bem-estar do beneficiario. Baixado via API "
        "Kaggle (<font face='Courier'>src/download_hacer.py</font>) usando "
        "<font face='Courier'>assets/kaggle.json</font>, e reorganizado em "
        "ImageFolder por emocao (<font face='Courier'>src/prepare_hacer.py</font>).",
        body))

    story.append(Paragraph("Distribuicao do HACER (apos organizacao)", base["Heading2"]))
    dist = [
        ["Emocao", "Imagens"],
        ["neutral", "138"],
        ["happy", "137"],
        ["angry", "97"],
        ["sad", "89"],
        ["disgust", "18"],
        ["Total", "479"],
    ]
    story.append(header_table(dist, [4 * cm, 3 * cm], header_color="#2a9d8f"))
    story.append(Spacer(1, 0.2 * cm))
    story.append(styled(
        "<b>disgust</b> e severamente sub-representada. Mitigamos com <b>class "
        "weights</b> inversamente proporcionais a frequencia na CrossEntropyLoss.",
        body))

    story.append(Paragraph("Pre-processamento e split", base["Heading2"]))
    story.append(styled(
        "Imagens redimensionadas para 64x64. Olivetti: grayscale, normalizacao "
        "[-1, 1]. HACER: RGB, normalizacao ImageNet. Augmentation de treino: "
        "flip horizontal, rotacao afim +/-10 graus, translacao 5-6%, color jitter "
        "(HACER). <b>Split estratificado por classe: 70/15/15</b>.", body))

    story.append(PageBreak())

    # ----- 4. Modelo -----
    story.append(Paragraph("4. Modelo", base["Heading1"]))
    story.append(Paragraph("Ferramenta utilizada", base["Heading2"]))
    story.append(styled(
        "<b>Python 3.14, PyTorch 2.12 (CPU), torchvision (ResNet18 pretreinada), "
        "scikit-learn, matplotlib + seaborn, kaggle API, reportlab.</b>", body))

    story.append(Paragraph("4.1. FaceCNN (Frente 1 - Olivetti)", base["Heading2"]))
    arq1 = [
        ["Camada", "Detalhes", "Saida"],
        ["Conv(1->32) + BN + ReLU + MaxPool", "kernel 3x3, pad 1", "32 x 32 x 32"],
        ["Conv(32->64) + BN + ReLU + MaxPool", "kernel 3x3, pad 1", "64 x 16 x 16"],
        ["Conv(64->128) + BN + ReLU + MaxPool", "kernel 3x3, pad 1", "128 x 8 x 8"],
        ["Conv(128->256) + BN + ReLU + AdaptivePool", "global pooling", "256 x 1 x 1"],
        ["Dropout(0.3) -> Linear(256->40)", "cabeca", "40 logits"],
    ]
    story.append(header_table(arq1, [7 * cm, 5 * cm, 4 * cm], header_color="#2a9d8f"))
    story.append(styled(
        f"<b>Parametros treinaveis: {oli['trainable_params']:,}</b>", body))

    story.append(Paragraph("4.2. FaceResNet18 (Frente 2 - HACER)", base["Heading2"]))
    arq2 = [
        ["Camada", "Detalhes", "Saida"],
        ["ResNet18 (ImageNet weights)", "backbone fine-tunado", "512 features"],
        ["Dropout(0.3) -> Linear(512->5)", "cabeca substituida", "5 logits"],
    ]
    story.append(header_table(arq2, [7 * cm, 5 * cm, 4 * cm], header_color="#2a9d8f"))
    story.append(styled(
        f"<b>Parametros treinaveis: {hac['trainable_params']:,}</b>", body))

    story.append(Paragraph("Hiperparametros", base["Heading2"]))
    hp = [
        ["Hiperparametro", "Olivetti (FaceCNN)", "HACER (ResNet18)"],
        ["Otimizador", "Adam", "Adam (weight decay 1e-4)"],
        ["Learning rate", f"{oli['lr']}", f"{hac['lr']}"],
        ["Scheduler", "CosineAnnealingLR", "CosineAnnealingLR"],
        ["Loss", "CrossEntropy", "CrossEntropy com class weights"],
        ["Batch size", f"{oli['batch_size']}", f"{hac['batch_size']}"],
        ["Epocas", f"{oli['epochs']}", f"{hac['epochs']}"],
        ["Device", oli["device"], hac["device"]],
    ]
    story.append(header_table(hp, [4 * cm, 5.5 * cm, 6.5 * cm], header_color="#2a9d8f"))

    # ----- 5. Resultados -----
    story.append(PageBreak())
    story.append(Paragraph("5. Resultados (execucao real)", base["Heading1"]))
    story.append(Paragraph("5.1. Resumo das metricas", base["Heading2"]))
    res = [
        ["Metrica", "Olivetti (FaceCNN)", "HACER (ResNet18)"],
        ["Tarefa", "Identidade (40 classes)", "Emocao (5 classes)"],
        ["Chance aleatoria", "2,5%", "20,0%"],
        ["Acuracia de teste",
         f"{oli['test_acc'] * 100:.2f}%", f"{hac['test_acc'] * 100:.2f}%"],
        ["Melhor val. acc.",
         f"{oli['best_val_acc'] * 100:.2f}%", f"{hac['best_val_acc'] * 100:.2f}%"],
        ["F1 macro (teste)", "0,9333", "0,4298"],
        ["Precision macro", "0,9250", "0,4533"],
        ["Recall macro", "0,9500", "0,4343"],
        ["Tempo treino", f"{oli['elapsed_sec']:.1f}s", f"{hac['elapsed_sec']:.1f}s"],
        ["Parametros",
         f"{oli['trainable_params']:,}", f"{hac['trainable_params']:,}"],
    ]
    story.append(header_table(res, [4 * cm, 6 * cm, 6 * cm], header_color="#e76f51"))
    story.append(Spacer(1, 0.3 * cm))

    story.append(Paragraph("5.2. Analise - Frente 1 (Olivetti)", base["Heading2"]))
    story.append(styled(
        "A CNN propria atingiu <b>95% no teste</b> - 38x acima da chance. Apenas "
        "2 dos 40 individuos foram confundidos. A <b>FaceCNN</b> (~400k parametros) "
        "e suficiente para identificacao facial em bases pequenas e bem controladas - "
        "cenario tipico de uma base de beneficiarios da Care Plus.", body))
    oli_curves = OUTPUTS / "olivetti" / "training_curves.png"
    if oli_curves.exists():
        story.append(Image(str(oli_curves), width=16 * cm, height=6.4 * cm))
    oli_cm = OUTPUTS / "olivetti" / "confusion_matrix.png"
    if oli_cm.exists():
        story.append(Spacer(1, 0.2 * cm))
        story.append(Image(str(oli_cm), width=12 * cm, height=12 * cm))

    story.append(PageBreak())
    story.append(Paragraph("5.3. Analise - Frente 2 (HACER)", base["Heading2"]))
    story.append(styled(
        f"Acuracia de <b>{hac['test_acc'] * 100:.2f}% em 5 classes</b> e ~2,6x a "
        "chance, dentro do esperado para CNN com ~350 imagens de treino e "
        "transfer learning. <b>happy</b> e a emocao mais bem reconhecida "
        "(F1=0,69, sorriso e visualmente distintivo). <b>disgust</b> nao foi "
        "reconhecida - so havia 2 amostras no teste e ~12 no treino, mesmo com "
        "class weight 5,17x. O modelo overfita ao treino (89%) e generaliza "
        "para 53% no teste, esperado em amostragem pequena.", body))
    per_class = [
        ["Emocao", "Precision", "Recall", "F1", "Suporte"],
        ["angry", "0,4348", "0,7143", "0,5405", "14"],
        ["disgust", "0,0000", "0,0000", "0,0000", "2"],
        ["happy", "0,8000", "0,6000", "0,6857", "20"],
        ["neutral", "0,4762", "0,5000", "0,4878", "20"],
        ["sad", "0,5556", "0,3571", "0,4348", "14"],
    ]
    story.append(header_table(per_class,
                              [3 * cm, 2.5 * cm, 2.5 * cm, 2.5 * cm, 2.5 * cm],
                              header_color="#e76f51"))
    story.append(Spacer(1, 0.2 * cm))
    hac_curves = OUTPUTS / "hacer" / "training_curves.png"
    if hac_curves.exists():
        story.append(Image(str(hac_curves), width=16 * cm, height=6.4 * cm))
    hac_cm = OUTPUTS / "hacer" / "confusion_matrix.png"
    if hac_cm.exists():
        story.append(Spacer(1, 0.2 * cm))
        story.append(Image(str(hac_cm), width=10 * cm, height=10 * cm))

    # ----- 6. Codigo -----
    story.append(PageBreak())
    story.append(Paragraph("6. Codigo", base["Heading1"]))
    arquivos = [
        ["Arquivo", "Conteudo"],
        ["src/model.py", "FaceCNN (propria) e FaceResNet18 (transfer learning)"],
        ["src/data.py", "Dataloaders Olivetti e HACER, split estratificado"],
        ["src/train.py", "Loop de treino, class weights, scheduler, metricas, plots"],
        ["src/download_hacer.py", "Download do HACER via Kaggle API"],
        ["src/prepare_hacer.py", "Reorganiza HACER em ImageFolder por emocao"],
        ["src/make_pdf.py", "Geracao deste PDF"],
        ["src/requirements.txt", "Dependencias"],
        ["README.md", "Instrucoes de execucao"],
    ]
    story.append(header_table(arquivos, [4.5 * cm, 11.5 * cm]))
    story.append(Spacer(1, 0.3 * cm))

    story.append(Paragraph("Como reproduzir", base["Heading2"]))
    cmd_style = ParagraphStyle(
        "Cmd", parent=body, fontName="Courier", fontSize=8.5, leading=11,
        backColor=colors.whitesmoke, borderPadding=6, leftIndent=4, rightIndent=4)
    story.append(Paragraph("pip install -r src/requirements.txt", cmd_style))
    story.append(Paragraph(
        "# Frente 1 - Olivetti (sem precisar do Kaggle)<br/>"
        "python -m src.train --mode demo --model facecnn --epochs 60 "
        "--batch-size 32 --lr 3e-3 --output-dir outputs/olivetti", cmd_style))
    story.append(Paragraph(
        "# Frente 2 - HACER (precisa de assets/kaggle.json preenchido)<br/>"
        "python -m src.download_hacer<br/>"
        "python -m src.prepare_hacer<br/>"
        "python -m src.train --mode hacer --data data/hacer_emotion "
        "--model resnet18 --epochs 25 --batch-size 32 --lr 3e-4 "
        "--output-dir outputs/hacer<br/>"
        "python -m src.make_pdf", cmd_style))

    # ----- 7. Link -----
    story.append(Paragraph("7. Link do repositorio", base["Heading1"]))
    story.append(styled(
        '<link href="https://github.com/GiantMazelliWasHere/IA-ML_H-Bit-Sprint-4_CNN" '
        'color="blue">https://github.com/GiantMazelliWasHere/IA-ML_H-Bit-Sprint-4_CNN</link>',
        body))

    # ----- 8. Conclusao -----
    story.append(Paragraph("8. Conclusao", base["Heading1"]))
    story.append(styled(
        "Entregamos duas frentes de CNN alinhadas ao cliente Care Plus: "
        f"<b>identificacao biometrica</b> (FaceCNN, {oli['test_acc'] * 100:.2f}% test "
        "acc em Olivetti) - viavel para autenticar beneficiarios em "
        "telemedicina; e <b>reconhecimento de emocao</b> (ResNet18 transfer "
        f"learning, {hac['test_acc'] * 100:.2f}% test acc em HACER) - base para um "
        "modulo de apoio a avaliacao de bem-estar mental durante teleconsulta. "
        "Ambas as arquiteturas sao CNNs (cumprindo o requisito), treinam em "
        "menos de 90 segundos em CPU e produzem todos os artefatos exigidos "
        "pela rubrica da sprint.", body))

    doc.build(story)


if __name__ == "__main__":
    DOCS.mkdir(parents=True, exist_ok=True)
    out = DOCS / "RELATORIO.pdf"
    build_document(out)
    print(f"[ok] {out}")
