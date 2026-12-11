"""Apply the final S1.2 vector-text edit to the regenerated cost chart."""
import io
import re
import zlib
from PIL.PdfParser import PdfParser

TEXT = re.compile(rb"\bBT\n.*?\nET\b", re.S)
BAR = re.compile(rb"rg\n\n([\d.]+ [\d.]+ m\n(?:[\d.]+ [\d.]+ l\n){3}h\n\nB)")


class Page:
    """Read indirect objects at their actual xref offsets; keep their binary bodies opaque."""
    def __init__(self, data):
        pdf = PdfParser(buf=data)
        assert len(pdf.pages) == 1
        entries = sorted((ofs, n) for n, (ofs, gen) in
                         pdf.xref_table.existing_entries.items() if gen == 0)
        self.header = data[:entries[0][0]]
        self.root, self.info = pdf.root_ref[0], pdf.info_ref[0]
        self.obj = {}
        for (a, n), (b, _) in zip(entries, entries[1:]+[(pdf.last_xref_section_offset, 0)]):
            raw = data[a:b]
            head = f"{n} 0 obj\n".encode()
            assert raw.startswith(head) and raw.endswith(b"endobj\n")
            self.obj[n] = raw[len(head):-len(b"endobj\n")]
        assert set(self.obj) == set(range(1, max(self.obj)+1))

    def content(self):
        return zlib.decompress(self.obj[9].split(b"stream\n", 1)[1])

    def save(self, content):
        packed = zlib.compress(content, 9)
        header = self.obj[9].split(b"stream\n", 1)[0]
        self.obj[9] = header+b"stream\n"+packed+b"\nendstream\n"
        self.obj[12] = f"{len(packed)}\n".encode()
        out = io.BytesIO(self.header)
        out.seek(0, 2)
        offsets = []
        for n in range(1, max(self.obj)+1):
            offsets.append(out.tell())
            out.write(f"{n} 0 obj\n".encode()+self.obj[n]+b"endobj\n")
        xref = out.tell()
        size = len(offsets)+1
        out.write(f"xref\n0 {size}\n0000000000 65535 f \n".encode())
        for offset in offsets:
            out.write(f"{offset:010d} 00000 n \n".encode())
        out.write(f"trailer\n<< /Size {size} /Root {self.root} 0 R /Info {self.info} 0 R >>\n"
                  f"startxref\n{xref}\n%%EOF\n".encode())
        return out.getvalue()


def font_widths(page):
    table = page.obj[25]
    return {chr(int(first)+j): int(width)/1000
            for first, values in re.findall(rb"(\d+)\s+\[([\d\s]+)\]", table)
            for j, width in enumerate(values.split())}



def relabel_cost(path):
    page=Page(path.read_bytes())
    donor=page
    widths=font_widths(page)
    glyphs = zlib.decompress(donor.obj[23].split(b"stream\n", 1)[1])

    def label(word, font, size, x, y):
        for c in word:
            i = 2*ord(c)
            assert int.from_bytes(glyphs[i:i+2], "big") and c in widths
        return (f"/{font} {size:g} Tf\n1 0 0 1 {x:.8f} {y:g} Tm\n"
                f"<{word.encode('utf-16be').hex()}> Tj\n").encode()

    def width(word, size):
        return size*sum(widths[c] for c in word)


    old=page.content()
    def replace(m):
        tokens=re.findall(rb"\(([^()]*)\)",m[0])
        line=b"".join(tokens).replace(b"\0",b"")
        if line!=b"FNO fixed point + Anderson":
            return m[0]
        word="Anderson from FNO final iterate"
        return b"BT\n"+label(word,"F1",7.8,111.677625-width(word,7.8),0)+b"ET"
    new=TEXT.sub(replace,old)
    assert new!=old and TEXT.sub(b"",new)==TEXT.sub(b"",old)
    assert len(BAR.findall(old.partition(b"BT\n")[0]))==18
    path.write_bytes(page.save(new))
