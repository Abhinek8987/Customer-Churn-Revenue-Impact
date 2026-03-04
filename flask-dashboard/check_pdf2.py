import fitz
doc = fitz.open('test_report.pdf')
with open('pdf_layout_out.txt', 'w', encoding='utf-8') as f:
    f.write(f'Total pages: {len(doc)}\n')
    for i in range(len(doc)):
        f.write(f'\n--- PAGE {i+1} ---\n')
        for b in doc[i].get_text('dict')['blocks']:
            if b['type'] == 0:
                text = ' '.join([l['spans'][0]['text'] for l in b['lines']])[:50]
                f.write(f'TEXT Y:[{b["bbox"][1]:.1f} to {b["bbox"][3]:.1f}] -> {text}\n')
            elif b['type'] == 1:
                f.write(f'IMAGE Y:[{b["bbox"][1]:.1f} to {b["bbox"][3]:.1f}] H:{b["bbox"][3]-b["bbox"][1]:.1f}\n')
