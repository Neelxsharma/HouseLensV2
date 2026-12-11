from pathlib import Path
from zipfile import ZipFile
from lxml import etree
from PIL import Image, ImageDraw, ImageFont
from datetime import datetime, timezone
import re

ROOT = Path(r"G:\Fontys\Projects\Houselens")
WORK = ROOT / "docx_work"
REFERENCE = Path(r"G:\Fontys\Projects\CoenDillenAI\CoenAI_V1_Portfolio_Snapshot.docx")
OUTPUT = ROOT / "HouseLens_Portfolio_Snapshot.docx"
MEDIA = WORK / "visuals"
MEDIA.mkdir(parents=True, exist_ok=True)

W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
WP_NS = "http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing"
NS = {"w": W_NS, "wp": WP_NS}
XML_SPACE = "{http://www.w3.org/XML/1998/namespace}space"
FONT_REG = r"C:\Windows\Fonts\segoeui.ttf"
FONT_BOLD = r"C:\Windows\Fonts\segoeuib.ttf"

NAVY = "#18243A"
INK = "#202735"
RED = "#B3212B"
GOLD = "#D39A3C"
TEAL = "#176B5B"
MUTED = "#68737D"
PALE = "#F6F8F6"
PAPER = "#FFFFFF"
BORDER = "#D9DFDC"
LIGHT_BLUE = "#EDF1F6"

def font(size, bold=False):
    path = FONT_BOLD if bold else FONT_REG
    if not Path(path).exists():
        path = r"C:\Windows\Fonts\arialbd.ttf" if bold else r"C:\Windows\Fonts\arial.ttf"
    return ImageFont.truetype(path, size)

def center_text(draw, center_x, y, text, fnt, fill):
    box = draw.textbbox((0, 0), text, font=fnt)
    draw.text((int(center_x - (box[2] - box[0]) / 2), y), text, font=fnt, fill=fill)

def pill(draw, box, fill, outline=None, radius=10, width=1):
    draw.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=width)

def build_landing_overview():
    w, h = 782, 258
    im = Image.new("RGB", (w, h), "#F8F9F7")
    d = ImageDraw.Draw(im)
    center_text(d, w / 2, 12, "DUTCH HOUSING MARKET INTELLIGENCE", font(10, True), MUTED)
    center_text(d, w / 2, 33, "A clearer picture of your next home.", font(25, True), NAVY)
    center_text(d, w / 2, 67, "Explore Dutch homes, local price context, and the facts behind an estimate.", font(13), MUTED)
    pill(d, (32, 96, 750, 211), PAPER, BORDER, 12, 1)
    d.text((49, 107), "I'm looking to", font=font(11, True), fill=INK)
    pill(d, (49, 128, 168, 158), "#F2F5F3", BORDER, 14, 1)
    pill(d, (51, 130, 109, 156), "#E4EFEC", None, 12)
    center_text(d, 80, 135, "Buy", font(12, True), TEAL)
    center_text(d, 138, 135, "Rent", font(12), INK)
    pill(d, (49, 171, 575, 199), "#F0F3EF", None, 8)
    d.text((64, 177), "Enter a Dutch address or town", font=font(12), fill="#77817D")
    pill(d, (589, 171, 733, 199), TEAL, None, 8)
    center_text(d, 661, 178, "Check value", font(12, True), PAPER)
    center_text(d, w / 2, 224, "Official property facts   ·   Local price trends   ·   Buy or rent", font(11), MUTED)
    pill(d, (657, 14, 748, 34), "#EAF0EF", None, 10)
    center_text(d, 702, 18, "LOCAL DEMO", font(8, True), TEAL)
    im.save(MEDIA / "image1.png", optimize=True)

def build_estimate_workflow():
    w, h = 745, 280
    im = Image.new("RGB", (w, h), "#F4F5F7")
    d = ImageDraw.Draw(im)
    d.text((28, 17), "How a Dutch estimate is assembled", font=font(20, True), fill=NAVY)
    d.text((29, 45), "Property records and market statistics remain visible beside the model output.", font=font(12), fill=MUTED)
    labels = [
        ("Address", "PDOK\nLocatieserver"),
        ("Property facts", "BAG · BRK\noptional 3DBAG"),
        ("Market baseline", "CBS municipality\naverage sale price"),
        ("Market update", "Municipal PBK\nquarterly index"),
        ("Feature factor", "Random Forest\nproperty features"),
    ]
    box_w, box_h, gap = 118, 88, 16
    start_x, top = 29, 87
    for i, (title, body) in enumerate(labels):
        x = start_x + i * (box_w + gap)
        pill(d, (x, top, x + box_w, top + box_h), PAPER, BORDER, 10, 1)
        pill(d, (x + 9, top + 9, x + 31, top + 31), "#E7EFED", None, 11)
        center_text(d, x + 20, top + 13, str(i + 1), font(10, True), TEAL)
        d.text((x + 9, top + 39), title, font=font(11, True), fill=NAVY)
        for j, line in enumerate(body.split("\n")):
            d.text((x + 9, top + 57 + j * 14), line, font=font(9), fill=MUTED)
        if i < len(labels) - 1:
            x1 = x + box_w + 3
            x2 = x + box_w + gap - 3
            cy = top + box_h / 2
            d.line((x1, cy, x2, cy), fill=RED, width=2)
            d.polygon([(x2, cy), (x2 - 6, cy - 4), (x2 - 6, cy + 4)], fill=RED)
    pill(d, (58, 198, 687, 247), "#E8EEF5", None, 10)
    center_text(d, w / 2, 207, "CBS municipality average  ×  PBK market update  ×  property feature factor", font(12, True), NAVY)
    center_text(d, w / 2, 227, "= demonstration estimate", font(11), TEAL)
    im.save(MEDIA / "image2.png", optimize=True)

def build_sample_coverage():
    w, h = 1207, 197
    im = Image.new("RGB", (w, h), NAVY)
    d = ImageDraw.Draw(im)
    d.text((26, 17), "DUTCH MODEL COVERAGE", font=font(10, True), fill="#E4B665")
    d.text((26, 39), "A small local sample drives the property-feature factor", font=font(23, True), fill=PAPER)
    metrics = [
        ("100", "sample records"),
        ("4", "postcode areas"),
        ("2", "cities"),
        ("0", "Capelle training sales"),
    ]
    positions = [36, 325, 614, 903]
    for i, (value, label) in enumerate(metrics):
        x = positions[i]
        d.text((x, 95), value, font=font(31, True), fill="#FFFFFF" if i != 3 else "#E8B85E")
        d.text((x + 70, 106), label, font=font(13), fill="#D9E0E8")
        if i < 3:
            d.line((x + 255, 98, x + 255, 141), fill="#485469", width=1)
    d.text((26, 161), "Utrecht and Amersfoort sample  ·  CBS supplies the broader municipality baseline", font=font(12), fill="#D4DCE5")
    im.save(MEDIA / "image3.png", optimize=True)

def build_search_separation():
    w, h = 740, 137
    im = Image.new("RGB", (w, h), "#F4F5F7")
    d = ImageDraw.Draw(im)
    d.text((18, 8), "WEB SEARCH DOES NOT SET THE PRICE", font=font(10, True), fill=RED)
    pill(d, (18, 31, 350, 104), PAPER, BORDER, 10, 1)
    pill(d, (37, 43, 103, 66), "#E8EEF5", None, 11)
    center_text(d, 70, 48, "TAVILY", font(9, True), NAVY)
    d.text((116, 44), "Optional web search", font=font(13, True), fill=NAVY)
    d.text((116, 68), "Returns linked source context", font=font(11), fill=MUTED)
    pill(d, (390, 31, 722, 104), PAPER, BORDER, 10, 1)
    pill(d, (409, 43, 476, 66), "#E6F0EC", None, 11)
    center_text(d, 442, 48, "MODEL", font(9, True), TEAL)
    d.text((489, 44), "Dutch price estimate", font=font(13, True), fill=NAVY)
    d.text((489, 68), "CBS context + property features", font=font(11), fill=MUTED)
    d.line((370, 44, 370, 94), fill="#C6CED0", width=2)
    center_text(d, w / 2, 115, "Search results do not train or automatically adjust the valuation model.", font(10), MUTED)
    im.save(MEDIA / "image4.png", optimize=True)

def set_text_node(node, text):
    node.text = text
    if text.startswith(" ") or text.endswith(" "):
        node.set(XML_SPACE, "preserve")
    else:
        node.attrib.pop(XML_SPACE, None)

def set_run_text(run, text):
    nodes = run.xpath(".//w:t", namespaces=NS)
    if not nodes:
        r = run.find(f"{{{W_NS}}}rPr")
        t = etree.Element(f"{{{W_NS}}}t")
        run.append(t)
        nodes = [t]
    set_text_node(nodes[0], text)
    for node in nodes[1:]:
        node.text = ""

def set_paragraph_text(paragraph, text):
    nodes = paragraph.xpath(".//w:t", namespaces=NS)
    if not nodes:
        raise ValueError("Expected an existing text node for paragraph edit")
    set_text_node(nodes[0], text)
    for node in nodes[1:]:
        node.text = ""

def set_cell_text(cell, text):
    for br in cell.xpath(".//w:br", namespaces=NS):
        br.getparent().remove(br)
    nodes = cell.xpath(".//w:t", namespaces=NS)
    if not nodes:
        raise ValueError("Expected an existing text node for table cell edit")
    set_text_node(nodes[0], text)
    for node in nodes[1:]:
        node.text = ""

def set_rich_cell(cell, run_texts):
    p = cell.xpath("./w:p", namespaces=NS)[0]
    runs = p.xpath("./w:r", namespaces=NS)
    if len(runs) < len(run_texts):
        raise ValueError("The reference callout has fewer text runs than expected")
    for i, run in enumerate(runs):
        set_run_text(run, run_texts[i] if i < len(run_texts) else "")

def set_table_rows(table, data):
    rows = table.xpath("./w:tr", namespaces=NS)
    if len(rows) != len(data):
        raise ValueError(f"Table row count mismatch {len(rows)} != {len(data)}")
    for row, values in zip(rows, data):
        cells = row.xpath("./w:tc", namespaces=NS)
        if len(cells) != len(values):
            raise ValueError(f"Table cell count mismatch {len(cells)} != {len(values)}")
        for cell, value in zip(cells, values):
            set_cell_text(cell, value)

def build_docx():
    with ZipFile(REFERENCE, "r") as src:
        source_infos = src.infolist()
        parts = {info.filename: src.read(info.filename) for info in source_infos}
        zip_comment = src.comment

    root = etree.fromstring(parts["word/document.xml"])
    body = root.find(".//w:body", namespaces=NS)
    children = list(body)

    set_paragraph_text(children[0], "HouseLens Portfolio Snapshot")
    metadata = children[1].xpath("./w:r", namespaces=NS)
    meta_parts = [
        "Version 1.0   |   8",
        " November",
        " 2026   |   ",
        "local Dutch housing prototype",
    ]
    for run, value in zip(metadata, meta_parts):
        set_run_text(run, value)

    tables = {}
    for idx in [2, 10, 14, 29, 46, 48, 60]:
        tables[idx] = children[idx]
    summary = tables[2].xpath("./w:tr/w:tc", namespaces=NS)[0]
    set_rich_cell(summary, [
        "Project summary", ":", "  ",
        "HouseLens is a local Streamlit prototype for exploring Dutch homes and housing-market context. It resolves addresses to public building records, combines municipality-level CBS prices with a small Random Forest feature model, and presents its sources and limits alongside the estimate. A separate Ames, Iowa demo shows the model-training workflow.",
        "", "",
    ])

    set_paragraph_text(children[4], "Project at a glance")
    set_paragraph_text(children[6],
        "The landing page lets visitors choose buying or renting and begin an address search. A separate Ames, Iowa exercise compares regression models on 1,460 labelled sales; its roughly $18,530 holdout MAE describes that US dataset only.")

    technology = [
        ["Tool", "Role in HouseLens"],
        ["Python", "Runs the application logic, model workflow and public-service requests."],
        ["Streamlit", "Builds the local website, landing page, forms, navigation, metrics and charts."],
        ["pandas", "Reads and cleans CSV/JSON data, prepares model features and combines CBS context."],
        ["scikit-learn + joblib", "Trains regression models, handles missing values and stores the Ames model artifact."],
        ["PDOK, BAG, BRK + 3DBAG", "Resolve addresses and return registered dwelling, parcel and optional 3D-building facts."],
        ["CBS + Kadaster PBK", "Supply a municipality sale-price baseline and quarterly market-index updates."],
        ["PyDeck, Matplotlib + Tavily", "Map property/parcel locations, draw model charts and optionally return linked web-search results."],
    ]
    set_table_rows(tables[10], technology)

    distinction = tables[14].xpath("./w:tr/w:tc", namespaces=NS)[0]
    set_rich_cell(distinction, [
        "Key distinction  ",
        "HouseLens does not use a generative AI model to price Dutch homes. The estimate combines a small scikit-learn property-feature factor with CBS municipality data; optional web search is separate.",
    ])

    set_paragraph_text(children[19], "How HouseLens estimates a Dutch home")
    set_paragraph_text(children[20],
        "PDOK and public registries supply address facts; CBS and Kadaster provide market context. A small Random Forest adjusts that baseline. The Ames model is separate.")
    steps = [
        ("1. Enter an address  ", "The landing page passes the address and Buy/Rent choice to the housing view."),
        ("2. PDOK resolves the address  ", "Locatieserver returns registered address matches and identifiers."),
        ("3. Registry facts fill in the property  ", "BAG supplies dwelling facts; BRK adds parcel details; optional 3DBAG adds building attributes."),
        ("4. CBS sets the local market context  ", "CBS supplies a municipality average; the latest PBK index updates market movement."),
        ("5. The feature model adjusts the context  ", "A Random Forest estimates a feature factor from 100 Dutch records and adjusts the indexed CBS baseline."),
    ]
    for idx, (label, detail) in zip(range(21, 26), steps):
        runs = children[idx].xpath("./w:r", namespaces=NS)
        if len(runs) < 2:
            raise ValueError(f"Expected two styled runs for step paragraph {idx}")
        set_run_text(runs[0], label)
        set_run_text(runs[1], detail)
        for run in runs[2:]:
            set_run_text(run, "")

    set_paragraph_text(children[27], "Data used for the Dutch estimate")
    set_paragraph_text(children[28],
        "The Dutch model targets retailvalue in the 100-row sample. It excludes taxvalue; address-specific sale notes are references, not training labels.")
    data_table = [
        ["Source", "Contribution", "Coverage and caveat"],
        ["utrechthousingsmall.csv", "100 records; target retailvalue; features form a normalized property factor.", "Four Utrecht/Amersfoort postcode areas; no Capelle sales; taxvalue excluded."],
        ["PDOK, BAG, BRK, 3DBAG, CBS/Kadaster, Klavida", "Address facts, CBS sale-price baseline, PBK trend and permitted sale listings.", "Klavida's current feed has no photos or rentals; CBS is municipality-level."],
    ]
    set_table_rows(tables[29], data_table)

    set_paragraph_text(children[31], "What HouseLens can do:")
    set_paragraph_text(children[33],
        "Search an address, browse permitted sale records, compare market history, and review model results or optional web-search sources.")

    set_paragraph_text(children[38], "Limitations and responsible use:")
    set_paragraph_text(children[39], "Small sample, narrow geography.")
    set_paragraph_text(children[41],
        "CBS and PBK are municipality-level context, not address comparables; condition, renovation quality and exact neighbourhood demand are not modelled.")
    set_paragraph_text(children[43],
        "No rental feed, rent model or current listing photos; optional Tavily results are not valuation inputs.")

    set_paragraph_text(children[45], "Project files")
    file_table = [
        ["File", "Purpose"],
        ["app.py", "Streamlit pages, address lookup, CBS context, listings and optional web search."],
        ["train_model.py / HouseLens_training.ipynb", "Ames regression comparison, holdout metrics and prediction workflow."],
        ["data/train.csv + artifacts/house_price_model.joblib", "1,460 labeled Iowa sales; $18,530 holdout MAE applies to Ames only."],
        ["utrechthousingsmall.csv", "100 Dutch sample rows; target retailvalue; taxvalue excluded."],
        ["data/listings.csv + data/sale_calibrations.csv", "Demo listing and user-reported sale lower bound only."],
    ]
    set_table_rows(tables[46], file_table)

    scope = tables[48].xpath("./w:tr/w:tc", namespaces=NS)[0]
    set_rich_cell(scope, [
        "Current scope  ",
        "No Capelle-specific sales appear in the 100-row Utrecht/Amersfoort sample. Merelhoven’s reported sale above €515,000 is a date-unknown lower bound for that address only, not training data.",
    ])

    set_paragraph_text(children[52], "Recommended next steps")
    next_steps = [
        "Build a larger Dutch transaction dataset with recent, licensed sale records and clear geographic coverage.",
        "Evaluate by postcode, municipality and sale period; report Dutch MAE and uncertainty separately from Ames results.",
        "Connect a permitted rental feed and validate a separate model against completed rental outcomes.",
        "Display source, refresh time, missing fields and provider failures for every external-data section.",
        "Add recent neighbouring sales and neighbourhood price distributions to put the municipal average in context.",
        "Use listing photos only from providers with clear reuse rights, attribution and permitted display.",
    ]
    for idx, value in zip(range(53, 59), next_steps):
        set_paragraph_text(children[idx], value)

    set_paragraph_text(children[59], "Running HouseLens locally")
    command_table = [
        ["Install dependencies:", "python -m pip install -r requirements.txt"],
        ["Start the local website:", "streamlit run app.py"],
    ]
    set_table_rows(tables[60], command_table)

    set_paragraph_text(children[62], "References")
    references = [
        "PDOK Locatieserver; Kadaster BAG and BRK OGC services; 3DBAG building-model API. Current endpoints are listed in app.py.",
        "CBS StatLine table 83625NED and the CBS/Kadaster municipal PBK index. Source pages and update logic are linked in app.py.",
        "Klavida open sale feed and optional Tavily Search API. Setup, implementation and limitations: README.md and PROJECT_REPORT.md.",
    ]
    for idx, value in zip(range(63, 66), references):
        set_paragraph_text(children[idx], value)

    doc_props = root.xpath(".//wp:docPr", namespaces=NS)
    alt_texts = [
        ("HouseLens landing-page overview", "Representative overview showing the Buy/Rent choice and Dutch address search."),
        ("Dutch estimate workflow", "PDOK address lookup, BAG and BRK property facts, CBS baseline and PBK update, then the Random Forest feature factor."),
        ("Dutch model sample coverage", "100 sample records from four postcode areas in two cities, with no Capelle-specific training sales."),
        ("Separate web-search context", "Optional Tavily results and the CBS plus property-feature valuation path remain separate."),
    ]
    if len(doc_props) != 4:
        raise ValueError(f"Expected four inline images, found {len(doc_props)}")
    for node, (title, description) in zip(doc_props, alt_texts):
        node.set("title", title)
        node.set("descr", description)
    parts["word/document.xml"] = etree.tostring(root, encoding="UTF-8", xml_declaration=True, standalone=True)

    header = etree.fromstring(parts["word/header1.xml"])
    header_text = header.xpath(".//w:t", namespaces=NS)
    if len(header_text) < 2:
        raise ValueError("Unexpected header text structure")
    set_text_node(header_text[0], "HOUSELENS  |  ")
    set_text_node(header_text[1], "LOCAL PROTOTYPE")
    parts["word/header1.xml"] = etree.tostring(header, encoding="UTF-8", xml_declaration=True, standalone=True)

    footer = etree.fromstring(parts["word/footer1.xml"])
    footer_text = footer.xpath(".//w:t", namespaces=NS)
    if not footer_text:
        raise ValueError("Unexpected footer text structure")
    set_text_node(footer_text[0], "HouseLens submission snapshot  |  8 November 2026")
    parts["word/footer1.xml"] = etree.tostring(footer, encoding="UTF-8", xml_declaration=True, standalone=True)

    core = etree.fromstring(parts["docProps/core.xml"])
    core_ns = {
        "dc": "http://purl.org/dc/elements/1.1/",
        "dcterms": "http://purl.org/dc/terms/",
        "cp": "http://schemas.openxmlformats.org/package/2006/metadata/core-properties",
        "xsi": "http://www.w3.org/2001/XMLSchema-instance",
    }
    core_values = [
        ("dc:title", "HouseLens Portfolio Snapshot"),
        ("dc:subject", "Dutch housing analytics prototype: data, model, workflow and scope"),
        ("dc:creator", "HouseLens project"),
        ("cp:keywords", "HouseLens, Dutch housing, Streamlit, scikit-learn, CBS, PDOK"),
        ("dc:description", "Submission snapshot of a local HouseLens housing prototype."),
        ("cp:lastModifiedBy", "HouseLens project"),
        ("cp:revision", "1"),
    ]
    for qname, value in core_values:
        el = core.find(qname.replace(":", "}"), namespaces=core_ns) if False else None
        prefix, local = qname.split(":")
        el = core.find(f"{{{core_ns[prefix]}}}{local}")
        if el is not None:
            el.text = value
    now = datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")
    for local in ("created", "modified"):
        node = core.find(f"{{{core_ns['dcterms']}}}{local}")
        if node is not None:
            node.text = now
    parts["docProps/core.xml"] = etree.tostring(core, encoding="UTF-8", xml_declaration=True, standalone=True)

    doc_text = " ".join(n.text or "" for n in root.xpath(".//w:t", namespaces=NS))
    words = len(re.findall(r"\b[\w’€.-]+\b", doc_text))
    chars = len(doc_text)
    chars_no_spaces = len(re.sub(r"\s+", "", doc_text))
    paragraphs = len(root.xpath(".//w:p", namespaces=NS))
    app_ns = {"ep": "http://schemas.openxmlformats.org/officeDocument/2006/extended-properties"}
    app = etree.fromstring(parts["docProps/app.xml"])
    for local, value in [
        ("Pages", "4"),
        ("Words", str(words)),
        ("Characters", str(chars_no_spaces)),
        ("CharactersWithSpaces", str(chars)),
        ("Paragraphs", str(paragraphs)),
        ("TotalTime", "0"),
    ]:
        el = app.find(f"{{{app_ns['ep']}}}{local}")
        if el is not None:
            el.text = value
    title_nodes = app.xpath(".//*[local-name()='TitlesOfParts']//*[local-name()='lpstr']")
    if title_nodes:
        title_nodes[0].text = "HouseLens Portfolio Snapshot"
    parts["docProps/app.xml"] = etree.tostring(app, encoding="UTF-8", xml_declaration=True, standalone=True)

    for name in ["word/media/image1.png", "word/media/image2.png", "word/media/image3.png", "word/media/image4.png"]:
        img_path = MEDIA / name.split("/")[-1]
        if not img_path.exists():
            raise FileNotFoundError(img_path)
        parts[name] = img_path.read_bytes()

    with ZipFile(OUTPUT, "w") as out:
        out.comment = zip_comment
        for info in source_infos:
            out.writestr(info, parts[info.filename])

def main():
    build_landing_overview()
    build_estimate_workflow()
    build_sample_coverage()
    build_search_separation()
    build_docx()
    print(f"Created {OUTPUT}")

if __name__ == "__main__":
    main()

