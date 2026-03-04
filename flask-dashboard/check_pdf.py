import fitz
doc = fitz.open('test_report.pdf')
print(f'Total pages: {len(doc)}')
for i in range(len(doc)):
    print(f'\n--- PAGE {i+1} ---')
    blocks = doc[i].get_text('dict')['blocks']
    for b in blocks:
        if b['type'] == 0:
            text = ' '.join([l['spans'][0]['text'] for l in b['lines']])[:50]
            print(f'TEXT Y:[{b["bbox"][1]:.1f} to {b["bbox"][3]:.1f}] -> {text}')
        elif b['type'] == 1:
            print(f'IMAGE Y:[{b["bbox"][1]:.1f} to {b["bbox"][3]:.1f}] H:{b["bbox"][3]-b["bbox"][1]:.1f}')
