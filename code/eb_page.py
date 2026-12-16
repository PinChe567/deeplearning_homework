"""Embed the two Z3 datasets and load the other layers only when selected."""
from pathlib import Path
import argparse,json

def build(out):
    page=Path(__file__).with_name('eb_view.html').read_text(encoding='utf8')
    media=out/'reports/media'
    data=[]
    for k in ['L08','L09']:
        item=media/(k+'_z3.js')
        if item.is_file():
            data.append(item.read_text('utf8'))
        else:
            original=(out/'reports/Explorer.html').read_text('utf8')
            start=original.index("window.ebMovies['"+k+"_3']=")
            data.append(original[start:original.index('\n',start)+1])
    page=page.replace('/*CENTRAL_DATA*/','\n'.join(data))
    # Embedded center planes may be reused when adding optional analyses to an existing viewer.
    if all((media/f'{k}_z{z}.js').exists() for k in ['L08','L09'] for z in (6,7,8)):
        cross={}
        for k in ['L08','L09']:
            cross[k]={}
            for z in (3,6,7,8):
                source=data[['L08','L09'].index(k)] if z==3 else (media/f'{k}_z{z}.js').read_text(encoding='utf8')
                obj=json.loads(source.split('=',1)[1].strip().rstrip(';'))
                vals=[None]*706
                for i,frame in zip(obj['stacks'],obj['series']['fast']['frames']):vals[i]=frame['p']
                cross[k][str(z)]=vals
        page=page.replace('/*CROSS_DATA*/null',json.dumps(cross,separators=(',',':')))
    if all((media/f'V{i}_odor.js').exists() for i in range(1,4)):
        markup,script=Path(__file__).with_name('odor_view.html').read_text(encoding='utf8').split('<!--SCRIPT-->')
        page=page.replace('<!--ODOR_MARKUP-->',markup).replace('<!--ODOR_SCRIPT-->',script)
    assert len(page.encode('utf8'))<24*1024**2
    (out/'reports/Explorer.html').write_text(page,encoding='utf8')
    (out/'index.html').write_text('<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>FAST and AQuA · Drosophila</title><meta http-equiv="refresh" content="0;url=reports/Explorer.html"></head><body><a href="reports/Explorer.html">Open the FAST and AQuA viewer</a></body></html>',encoding='utf8')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path,nargs='?',default=Path('reproduced'))
    build(parser.parse_args().out)

