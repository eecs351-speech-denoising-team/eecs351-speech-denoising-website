"""Verify static report links, slide archive, and the published benchmark table."""
from collections import Counter
from html.parser import HTMLParser
import hashlib
import json
from pathlib import Path
import zipfile
from urllib.parse import unquote, urlsplit
from xml.etree import ElementTree

ROOT = Path(__file__).resolve().parents[1]


class Page(HTMLParser):
    def __init__(self, path):
        super().__init__()
        self.links = []
        self.ids = set()
        self.slides = 0
        self.feed(path.read_text())

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if attrs.get('id'):
            self.ids.add(attrs['id'])
        if tag == 'section' and 'slide' in attrs.get('class', '').split():
            self.slides += 1
        for attr in ('href', 'src', 'poster'):
            if attrs.get(attr):
                self.links.append(attrs[attr])


def main():
    pages = {path: Page(path) for path in ROOT.glob('*.html')}
    errors = []
    for path, page in pages.items():
        for link in page.links:
            url = urlsplit(link)
            if url.scheme or url.netloc:
                continue
            target = (path.parent / unquote(url.path)).resolve() if url.path else path
            if not target.exists() or (url.fragment and target in pages and unquote(url.fragment) not in pages[target].ids):
                errors.append(f'{path.name}: {link}')
    deck = ROOT/'reports/EECS351_Group11_Presentation.pptx'
    with zipfile.ZipFile(deck) as archive:
        pres = ElementTree.fromstring(archive.read('ppt/presentation.xml'))
        n = len(pres.findall('.//{http://schemas.openxmlformats.org/presentationml/2006/main}sldId'))
        if n != 10 or pages[ROOT/'presentation.html'].slides != n:
            errors.append('The classroom archives must both contain ten slides')
    archive_hashes = {
        'presentation.html': '3948fead3c4c7cc7bed5e2b3a1798bdb9e15c83a357a7d996cf54045ee332b8e',
        'assets/presentation/presentation.css': 'df9611322356204b61f6c875c36726703d0d962eeb34908fe8d93a374736cf93',
    }
    for name, expected in archive_hashes.items():
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest() != expected:
            errors.append(f'Classroom archive differs from revision 9822c7a: {name}')
    scores = ROOT/'reports/phase_refiner/test.json'
    if scores.exists():
        report = json.loads(scores.read_text())
        rows = report['per_file']
        if len({r['name'] for r in rows}) != 824 or len(rows) != 824 or Counter(r['name'].split('_')[0] for r in rows) != report['speakers']:
            errors.append('Incomplete test report')
        files = {'nmf': 'unfolded_nmf.pt', 'phase': 'phase_refiner.pt', 'waveform': 'waveform_refiner.pt'}
        for model, filename in files.items():
            digest = hashlib.sha256((ROOT/'models'/filename).read_bytes()).hexdigest()
            if digest != report['model_sha256'][model]:
                errors.append(f'{filename} differs from the evaluated checkpoint')
        html = (ROOT/'results.html').read_text().split('<!-- final-benchmark:start -->')[1].split('<!-- final-benchmark:end -->')[0]
        for system in ('nmf', 'phase', 'waveform'):
            means = [sum(r[system][m] for r in rows)/len(rows) for m in ('pesq', 'stoi', 'si_sdr', 'ssnr')]
            cells = ''.join(f'<td>{value:.3f}</td>' for value in means)
            if cells not in html:
                errors.append(f'Mean scores do not match the published row for {system}')
    if errors:
        raise SystemExit('\n'.join(errors))
    print(f'Validated {len(pages)} pages, the ten-slide archive and all local references.')


if __name__ == '__main__':
    main()
