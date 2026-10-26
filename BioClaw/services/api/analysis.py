"""Bounded CSV/TSV analysis adapters with structured artifacts."""
import csv
import html
import io
import math
from collections import Counter


def read_table(content):
    sample = content.lstrip('\ufeff')
    delimiter = '\t' if '\t' in sample.split('\n',1)[0] else ','
    try:
        rows = list(csv.reader(io.StringIO(sample),delimiter=delimiter,strict=True))
    except csv.Error as exc:
        raise ValueError('表格格式无效，请检查引号和分隔符。') from exc
    rows = [row for row in rows if any(cell.strip() for cell in row)]
    if len(rows)<2 or len(rows[0])<2:
        raise ValueError('表格至少需要一行表头、一行数据和两列。')
    if len(rows)>20001 or len(rows[0])>100:
        raise ValueError('交互分析支持最多 20,000 行、100 列。')
    if any(len(row)!=len(rows[0]) for row in rows[1:]):
        raise ValueError('表格存在列数不一致的行。')
    header = [cell.strip() for cell in rows[0]]
    if len(set(header))!=len(header) or any(not cell for cell in header):
        raise ValueError('表头不能为空或重复。')
    return header,rows[1:]


def number(text):
    try:
        value = float(text)
        return value if math.isfinite(value) else None
    except (ValueError,TypeError):
        return None


def csv_text(header, rows):
    stream = io.StringIO(newline='')
    writer = csv.writer(stream)
    def safe(cell):
        text = str(cell)
        return "'"+text if text.lstrip().startswith(('=','+','-','@')) and number(text) is None else cell
    writer.writerow([safe(cell) for cell in header])
    writer.writerows([[safe(cell) for cell in row] for row in rows])
    return stream.getvalue()


def svg_start(width=820,height=460):
    return f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}"><rect width="100%" height="100%" fill="white"/><g font-family="Arial, sans-serif" font-size="12" fill="#163047">'


def analyze(slug, content, params):
    header,rows = read_table(content)
    missing = sum(not cell.strip() or cell.strip().lower() in ('na','nan','null') for row in rows for cell in row)
    counts = Counter(row[0] for row in rows)
    duplicates = sum(count-1 for count in counts.values() if count>1)
    summary = {'rows':len(rows),'columns':len(header),'missing':missing,'duplicateIds':duplicates}
    artifacts = []
    if slug=='tablecheck':
        stats=[]
        for col,name in enumerate(header):
            values=[number(row[col]) for row in rows]
            finite=[v for v in values if v is not None]
            stats.append([name,len(finite),len(rows)-len(finite),round(sum(finite)/len(finite),6) if finite else ''])
        artifacts.append({'name':'column-summary.csv','type':'text/csv','content':csv_text(['column','numeric_count','non_numeric_count','mean'],stats)})
        summary['message'] = f'已检查 {len(rows)} 行、{len(header)} 列，发现 {missing} 个缺失单元格和 {duplicates} 个重复标识。'
    elif slug=='heatmap':
        if len(header)<3:
            raise ValueError('热图至少需要标识列和两个数值列。')
        values=[[number(cell) for cell in row[1:]] for row in rows]
        if any(v is None for row in values for v in row):
            raise ValueError('热图数值列存在缺失值或非数值，请先整理数据。')
        zscore=params.get('scale','row')=='row'
        limit=int(params.get('max_rows',30))
        if not 1<=limit<=100:
            raise ValueError('热图展示行数必须在 1 至 100 之间。')
        matrix=[]
        for row in values[:limit]:
            mean=sum(row)/len(row)
            std=math.sqrt(sum((v-mean)**2 for v in row)/len(row))
            matrix.append([(v-mean)/std if std else 0 for v in row] if zscore else row)
        low=min(min(row) for row in matrix); high=max(max(row) for row in matrix)
        bound=max(abs(low),abs(high)) or 1
        color_min,color_max=(-bound,bound) if zscore else (low,high)
        w=max(820,150+len(header[1:])*58);h=max(300,110+len(matrix)*22)
        svg=[svg_start(w,h),'<text x="24" y="28" font-size="18">Expression heatmap</text>']
        for c,label in enumerate(header[1:]):
            svg.append(f'<text x="{145+c*58}" y="62" text-anchor="middle">{html.escape(label[:9])}</text>')
        for r,row in enumerate(matrix):
            svg.append(f'<text x="108" y="{89+r*22}" text-anchor="end">{html.escape(rows[r][0][:16])}</text>')
            for c,value in enumerate(row):
                ratio=(value-color_min)/(color_max-color_min) if color_max!=color_min else 0.5
                if ratio<0.5:
                    t=ratio*2;rgb=tuple(round(a+(b-a)*t) for a,b in zip((41,98,167),(247,249,252)))
                else:
                    t=(ratio-.5)*2;rgb=tuple(round(a+(b-a)*t) for a,b in zip((247,249,252),(197,66,69)))
                svg.append(f'<rect x="{118+c*58}" y="{74+r*22}" width="56" height="20" fill="rgb{rgb}"><title>{value:.4f}</title></rect>')
        label='Row Z-score (population SD)' if zscore else 'Raw values'
        svg.append(f'<text x="118" y="{h-14}">{label} · blue {color_min:.2f} / red {color_max:.2f}</text></g></svg>')
        artifacts += [{'name':'heatmap.svg','type':'image/svg+xml','content':''.join(svg)},
            {'name':'heatmap-matrix.csv','type':'text/csv','content':csv_text(header,[[rows[i][0]]+row for i,row in enumerate(matrix)])}]
        summary['message']=f'已绘制前 {len(matrix)} 个特征、{len(header)-1} 个样本。'+('采用逐行 Z-score 标准化。' if zscore else '使用原始数值。')
        summary['displayedRows']=len(matrix)
    elif slug=='volcano':
        def find(names):
            return next((i for i,h in enumerate(header) if h.lower() in names),None)
        fc=find({'log2fc','log2foldchange','logfc'})
        pv=find({'padj','fdr','pvalue','p_value','p.value'})
        if fc is None or pv is None:
            raise ValueError('火山图需要 log2FC 和 padj / pvalue 列。')
        threshold=float(params.get('p_threshold',0.05));fold=float(params.get('fc_threshold',1))
        if not 0<threshold<=1 or not 0<fold<=100:
            raise ValueError('显著性阈值必须在 0 至 1 之间，倍数阈值必须在 0 至 100 之间。')
        points=[]
        for row in rows:
            x,p=number(row[fc]),number(row[pv])
            if x is None or p is None or not 0<=p<=1:
                raise ValueError('火山图存在无效倍数或概率值。')
            category='up' if p<=threshold and x>=fold else 'down' if p<=threshold and x<=-fold else 'neutral'
            points.append((x,-math.log10(max(p,1e-300)),category))
        xmax=max(2,fold*1.1,max(abs(x) for x,_,_ in points)*1.1)
        ymax=max(2,-math.log10(threshold)*1.1,max(y for _,y,_ in points)*1.1)
        sx=lambda x:80+(x+xmax)/(2*xmax)*680
        sy=lambda y:385-y/ymax*320
        svg=[svg_start(),'<text x="24" y="28" font-size="18">Volcano plot</text><path d="M80 55V385H760" fill="none" stroke="#8191a3"/>']
        for x in (-fold,fold):
            svg.append(f'<path d="M{sx(x):.2f} 55V385" stroke="#adb9c5" stroke-dasharray="4 4"/>')
        svg.append(f'<path d="M80 {sy(-math.log10(threshold)):.2f}H760" stroke="#adb9c5" stroke-dasharray="4 4"/>')
        for tick in range(5):
            x=-xmax+tick*xmax/2;y=tick*ymax/4
            svg.append(f'<text x="{sx(x):.1f}" y="405" text-anchor="middle">{x:.1f}</text><text x="70" y="{sy(y)+4:.1f}" text-anchor="end">{y:.1f}</text>')
        colors={'up':'#cf5259','down':'#2872c4','neutral':'#b7c2cc'}
        for row,(x,y,category) in zip(rows,points):
            svg.append(f'<circle cx="{sx(x):.2f}" cy="{sy(y):.2f}" r="3.5" fill="{colors[category]}" opacity="0.8"><title>{html.escape(row[0])}</title></circle>')
        svg.append('<text x="390" y="442">log2 fold change</text><text transform="translate(22 240) rotate(-90)">-log10 probability</text></g></svg>')
        summary.update(Counter(p[2] for p in points))
        summary['message']=f'已按 {header[pv]} ≤ {threshold}、|log2FC| ≥ {fold} 分类。'
        artifacts += [{'name':'volcano.svg','type':'image/svg+xml','content':''.join(svg)},
            {'name':'volcano-results.csv','type':'text/csv','content':csv_text(header+['direction'],[row+[point[2]] for row,point in zip(rows,points)])}]
    else:
        raise ValueError('该 Skill 尚未配置本地执行适配器。')
    return {'summary':summary,'artifacts':artifacts}
