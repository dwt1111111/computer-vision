"""教学版结果导出。只读取指标与预测，不参与反向传播或参数更新。"""
from pathlib import Path
from datetime import datetime
import csv
import html
import json
import os
import numpy as np


def new_result_dir(network, root='results'):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime('%Y%m%d-%H%M%S-%f')
    path = root / (stamp + '-' + network)
    path.mkdir()
    return path


class Samples:
    """取最先遇到的8个正确与8个错误样本；不是随机抽样。"""
    def __init__(self, mean=None, std=None):
        self.good, self.bad = [], []
        self.mean, self.std = mean, std

    def add(self, images, labels, predictions):
        for image, true, pred in zip(images, labels, predictions):
            target = self.good if int(true) == int(pred) else self.bad
            if len(target) >= 8:
                continue
            a = np.asarray(image)
            if self.mean is not None:
                a = a.transpose(1, 2, 0)
                a = a * np.asarray(self.std) + np.asarray(self.mean)
            target.append((np.clip(a, 0, 1), int(true), int(pred)))

    @property
    def items(self):
        return self.good + self.bad


def _atomic_text(path, text):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(text, encoding='utf-8')
    os.replace(temp, path)


def write_report(out, meta, history, truth, predictions, samples):
    """每次生成的页面只使用传入的实际观测；缺少逐轮数据时不画曲线。"""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    available = {f.name for f in font_manager.fontManager.ttflist}
    plt.rcParams['font.family'] = next((f for f in ['Microsoft YaHei', 'SimHei', 'Noto Sans CJK SC'] if f in available), 'DejaVu Sans')
    plt.rcParams['axes.unicode_minus'] = False
    plt.rcParams['axes.spines.top'] = False
    plt.rcParams['axes.spines.right'] = False
    out = Path(out)
    truth = np.asarray(truth, dtype=int)
    predictions = np.asarray(predictions, dtype=int)
    if truth.size == 0 or truth.shape != predictions.shape:
        raise ValueError('真实标签和预测标签须非空且一一对应')
    history = [dict(row) for row in history]
    test_accuracy = float(np.mean(truth == predictions))
    latest = history[-1] if history else {}
    payload = dict(meta, test_accuracy=test_accuracy, test_count=int(truth.size),
                   correct=int(np.sum(truth == predictions)), history=history,
                   updated_at=datetime.now().isoformat(timespec='seconds'),
                   sample_selection='最先遇到的最多8个正确样本与8个错误样本，非随机抽样')
    _atomic_text(out / 'metrics.json', json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False))
    columns = ['epoch', 'train_loss', 'train_accuracy', 'test_loss', 'test_accuracy', 'learning_rate']
    with (out / 'history.csv').open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(history)

    def save(fig, filename):
        fig.savefig(out / (filename + '.tmp.png'), dpi=160, facecolor='white', bbox_inches='tight')
        plt.close(fig)
        os.replace(out / (filename + '.tmp.png'), out / filename)

    figures = []
    if history:
        fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.0))
        for ax, names, title, scale in [(axes[0], ['train_accuracy', 'test_accuracy'], '准确率', 100),
                                       (axes[1], ['train_loss', 'test_loss'], '损失', 1)]:
            for key, color, label in zip(names, ['#18615a', '#c77835'], ['训练集', '独立测试集']):
                rows = [r for r in history if r.get(key) is not None]
                if rows:
                    ax.plot([r['epoch'] for r in rows], [r[key] * scale for r in rows],
                            color=color, label=label, marker='o' if len(rows) <= 10 else None, markersize=4)
            ax.set_title(title)
            ax.set_xlabel('实际记录的训练轮数')
            ax.set_ylabel('准确率（%）' if scale == 100 else '按样本平均的损失')
            ax.grid(alpha=.15)
            if ax.lines:
                ax.legend(frameon=False)
        fig.tight_layout()
        save(fig, 'learning-curves.png')
        figures.append(('训练曲线', 'learning-curves.png', '只连接本次实际记录的轮次。未记录的轮次不补造；测试与训练的曲线按标签区分。'))

    items = samples.items
    fig, axes = plt.subplots(max(1, (len(items) + 3) // 4), 4, figsize=(10, max(2.5, 2.4 * ((len(items) + 3) // 4))))
    labels = meta.get('classes', [])
    def label(index):
        return str(labels[index]) if 0 <= index < len(labels) else str(index)
    for ax in np.asarray(axes).flat:
        ax.axis('off')
    for ax, (image, true, pred) in zip(np.asarray(axes).flat, items):
        ax.imshow(np.asarray(image).squeeze(), cmap='gray' if np.asarray(image).squeeze().ndim == 2 else None)
        ax.set_title('真实 ' + label(true) + '\n预测 ' + label(pred),
                     color='#18615a' if true == pred else '#aa3c30', fontsize=10)
    fig.tight_layout()
    save(fig, 'predictions.png')
    figures.append(('预测对照', 'predictions.png', payload['sample_selection'] + '。绿色为正确，红色为误判。整体准确率由全部测试样本计算，不能由这些选例估计。'))

    n = len(labels) or int(max(truth.max(), predictions.max()) + 1)
    matrix = np.zeros((n, n), dtype=int)
    np.add.at(matrix, (truth, predictions), 1)
    np.savetxt(out / 'confusion.csv', matrix, delimiter=',', fmt='%d')
    if n <= 12:
        fig, ax = plt.subplots(figsize=(6, 5))
        picture = ax.imshow(matrix, cmap='Greens')
        fig.colorbar(picture, ax=ax, shrink=.8)
        ax.set_xticks(range(n), labels=[label(i) for i in range(n)])
        ax.set_yticks(range(n), labels=[label(i) for i in range(n)])
        ax.set_xlabel('预测类别'); ax.set_ylabel('真实类别')
        ax.set_title('全部测试样本的混淆矩阵')
    else:
        fig, ax = plt.subplots(figsize=(10, 5))
        mistakes = matrix.copy(); np.fill_diagonal(mistakes, 0)
        pairs = [(int(mistakes[i, j]), i, j) for i, j in zip(*np.nonzero(mistakes))]
        pairs = sorted(pairs, reverse=True)[:12][::-1]
        if pairs:
            ax.barh([label(i) + ' → ' + label(j) for _, i, j in pairs], [v for v, _, _ in pairs], color='#c77835')
            ax.set_xlabel('错误图片数量')
        else:
            ax.text(.5, .5, '本次评估未出现误判', ha='center', va='center', transform=ax.transAxes)
        ax.set_title('全部测试样本中最多见的12种混淆')
    fig.tight_layout()
    save(fig, 'confusion.png')
    figures.append(('错误分析', 'confusion.png', '根据本次全部测试样本统计；完整混淆矩阵已保存为 confusion.csv，行是真实类别，列是预测类别。'))

    esc = lambda value: html.escape(str(value), quote=True)
    modes = {'training': '训练进行中', 'complete': '训练完成', 'smoke_test': '流程检查', 'evaluation_only': '已有模型测试'}
    mode = meta.get('mode', 'complete')
    warnings = list(meta.get('notes', []))
    if mode == 'smoke_test':
        warnings.insert(0, '这是少量样本的流程检查，不代表完整训练质量，也不能作为正式实验成绩。')
    accuracy = f'{test_accuracy:.2%}'
    train_acc = latest.get('train_accuracy')
    cards = [('独立测试准确率', accuracy), ('测试图片', str(truth.size)),
             ('已记录轮数', str(len(history))),
             ('前五类命中率', f"{meta['top5_accuracy']:.2%}") if meta.get('top5_accuracy') is not None
             else ('训练准确率', f'{train_acc:.2%}' if train_acc is not None else '未记录')]
    card_html = ''.join('<div><span>' + esc(k) + '</span><strong>' + esc(v) + '</strong></div>' for k, v in cards)
    plot_html = ''.join('<section><h2>' + esc(title) + '</h2><a href="' + filename + '"><img src="' + filename + '" alt="' + esc(title) + '"></a><p>' + esc(note) + '</p></section>' for title, filename, note in figures)
    notes = ''.join('<li>' + esc(note) + '</li>' for note in warnings)
    field_names = dict(network='网络', dataset='数据集', mode='运行状态', epochs='训练轮数',
                       batch_size='每批图片数', test_loss='独立测试损失', evaluate_accuracy='评估接口准确率',
                       checkpoint_epoch='所用权重轮次', weights='权重文件', device='计算设备',
                       top5_accuracy='前五类命中率', planned_epochs='计划轮数', current_epoch='当前轮次',
                       train_count='训练图片数', example='教师示例')
    def setting_value(k, v):
        if k == 'mode': return modes.get(v, v)
        if k in ('top5_accuracy', 'evaluate_accuracy'): return f'{v:.2%}'
        if k == 'example': return '是，仅供查看输出形式'
        return v
    settings = ''.join('<tr><th>' + esc(field_names.get(k, k)) + '</th><td>' + esc(setting_value(k, v)) + '</td></tr>' for k, v in meta.items() if k not in ['classes', 'notes'])
    if meta.get('example'):
        notes = '<li><strong>教师示例：这不是学生本人运行的成绩。</strong></li>' + notes
    document = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>实验结果 · NETWORK</title><style>
:root{--ink:#163a35;--paper:#f4f1e9;--line:#c8d1c9}*{box-sizing:border-box}body{margin:0;background:var(--paper);color:#233a35;font-family:"Microsoft YaHei","Noto Sans CJK SC",sans-serif;line-height:1.7}main{max-width:1100px;margin:auto;padding:45px 5vw}header{border-top:5px solid var(--ink);padding:30px 0 20px}.eyebrow{font:13px Consolas,monospace;letter-spacing:.13em;text-transform:uppercase}h1{font:clamp(36px,6vw,64px) Georgia,"Noto Serif CJK SC",serif;line-height:1.1;margin:18px 0}h1 small{display:block;font:17px "Microsoft YaHei",sans-serif;margin-top:20px;letter-spacing:.1em}.status{display:inline-block;border:1px solid var(--ink);padding:3px 14px;font-size:13px}.metrics{display:grid;grid-template-columns:2fr 1fr 1fr 1fr;border-top:1px solid var(--line);border-bottom:1px solid var(--line);margin:20px 0 30px}.metrics div{padding:20px 12px;border-right:1px solid var(--line)}.metrics div:last-child{border:0}.metrics span{display:block;font-size:13px}.metrics strong{font:30px Georgia,serif;display:block;margin-top:10px}.metrics div:first-child strong{font-size:48px}section{padding:25px 0;border-bottom:1px solid var(--line)}h2{font-size:22px;font-weight:500;letter-spacing:.05em}img{display:block;max-width:100%;height:auto;background:white}section p{font-size:14px;color:#536660}table{border-collapse:collapse;width:100%;font-size:14px}td,th{border-bottom:1px solid var(--line);text-align:left;padding:10px;overflow-wrap:anywhere}th{width:32%;font-weight:500}a{color:#145c51}footer{font:12px Consolas,monospace;padding:30px 0;color:#60756c}.notice{border-left:3px solid #bd6c28;padding-left:18px}li{margin:6px 0}.links{display:flex;gap:20px;flex-wrap:wrap}@media(max-width:650px){main{padding:20px}.metrics{grid-template-columns:1fr 1fr}.metrics strong{font-size:26px}.metrics div:first-child strong{font-size:38px}}@media print{body{background:white}main{padding:0}section{break-inside:avoid}header{border-top-width:2px}}
</style><main><header><div class="eyebrow">COMPUTER VISION / EXPERIMENT RECORD</div><h1>NETWORK<small>DATASET · 模型学习与识别结果</small></h1><span class="status">STATUS</span><p>这里展示本项目实际计算的指标与预测。点击图片可查看原图，打印页面可保存为 PDF。</p></header><div class="metrics">CARDS</div><ul class="notice">NOTES</ul>PLOTS<section><h2>实验配置与可复核数据</h2><table>SETTINGS</table><p class="links"><a href="metrics.json">指标 JSON</a><a href="history.csv">逐轮 CSV</a><a href="confusion.csv">完整混淆矩阵</a></p></section><footer>UPDATED · 本地离线报告，无需启动网页服务。</footer></main></html>'''
    for token, value in [('NETWORK', esc(meta['network'])), ('DATASET', esc(meta['dataset'])),
                         ('STATUS', esc(modes.get(mode, mode))), ('CARDS', card_html), ('NOTES', notes),
                         ('PLOTS', plot_html), ('SETTINGS', settings), ('UPDATED', esc(payload['updated_at']))]:
        document = document.replace(token, value)
    _atomic_text(out / 'index.html', document)
    _atomic_text(out.parent / 'latest.json', json.dumps({'directory': out.name}, ensure_ascii=False))
    return out / 'index.html'


def save_lenet_results(history, model, test_x, test_y, test_loss, test_accuracy):
    out = new_result_dir('LeNet')
    prob = model.predict(test_x, batch_size=128, verbose=0)
    predictions = np.argmax(prob, axis=1)
    samples = Samples()
    samples.add(np.asarray(test_x), np.asarray(test_y), predictions)
    # val_accuracy is deliberately not renamed "test accuracy": original validation overlaps training.
    rows = [dict(epoch=i + 1, train_loss=float(history['loss'][i]), train_accuracy=float(history['accuracy'][i]),
                 test_loss=None, test_accuracy=None) for i in range(len(history['loss']))]
    meta = dict(network='LeNet', dataset='MNIST', mode='complete', epochs=len(rows), batch_size=32,
                test_loss=float(test_loss), evaluate_accuracy=float(test_accuracy), classes=list(range(10)),
                notes=['原 Notebook 的验证集取自训练集前5000张，与训练数据重叠；曲线仅绘制训练指标，独立测试值单独报告。',
                       '预测图是选取的正确与错误案例，不能作为整体准确率的估计。'])
    page = write_report(out, meta, rows, test_y, predictions, samples)
    model.save(str(out / 'final-model.keras'))
    print('结果已保存：', page.resolve())
    return page
