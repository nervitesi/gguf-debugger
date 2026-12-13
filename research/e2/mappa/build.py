"""Responsive edition. Keep the 71-file E2 receipt and all measurements immutable."""
import argparse
from pathlib import Path

from ..design import HERE, insist, sha
from ..verify import read

OUTPUT = Path(__file__).with_name('qwen.html')
CSS = """@media(max-width:720px){
.controls{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(226px,100%),1fr))}
.controls label{grid-template-columns:minmax(0,1fr)}
.controls select{min-width:0;width:100%;min-height:44px;font-size:16px}
}
@media(max-width:490px){
#plates,#effectbars{grid-template-columns:repeat(6,minmax(0,1fr));gap:10px 2px}
#plates button{height:94px}#plates button i{height:57px}
.centered{height:85px}
}
"""


def page():
    source = HERE/'atlas.html'
    insist(sha(source)==read('closure.json')['files']['research/e2/atlas.html'], 'different source')
    html = source.read_text()
    insist(html.count('</style>')==1, 'style position')
    return html.replace('</style>',CSS+'</style>')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    if parser.parse_args().check:
        insist(OUTPUT.read_text()==page(), 'different responsive edition')
    else:
        OUTPUT.write_text(page())
    print(sha(OUTPUT))
