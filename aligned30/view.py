"""Self-contained local scorecard. No network or third-party scripts."""
import json


def dashboard(dest,rows,seed,epoch,pairs):
    data={k:v['metrics'] for k,v in rows.items()}
    html="""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>交通小目标检测 · 统一对照</title>
<style>
*{box-sizing:border-box}body{background:#f2f5f8;color:#162c42;font:15px/1.65 system-ui,"Microsoft YaHei",sans-serif;margin:0}
main{max-width:1100px;padding:28px 18px 48px;margin:auto}
header{background:#102b46;color:white;padding:25px 30px;border-radius:15px}
h1{font-size:clamp(22px,4vw,32px);margin:3px 0}header p{color:#c4d7e8;margin:4px 0}b{color:#80e1d0;letter-spacing:1px}
section{background:white;border:1px solid #dce3ea;padding:18px 22px;border-radius:14px;margin-top:15px;overflow:auto}
h2{font-size:19px;margin:0 0 10px}p{margin:8px 0;color:#516579}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;white-space:nowrap}
th,td{text-align:right;padding:8px 11px;border-bottom:1px solid #e2e8ee}td:first-child,th:first-child{text-align:left;font-weight:600}
th{font-size:13px;background:#eff4f8}td.up{color:#07634f;background:#e5f6ef}td.down{color:#a63c25;background:#fff0ea}
small{display:block;font-weight:400;color:#66798b}select{font:inherit;color:#10314b;padding:5px 13px;border:1px solid #a2b3bf;border-radius:7px;background:white}
.choices{display:flex;gap:12px;align-items:center;flex-wrap:wrap;margin-bottom:14px}
.hint{color:#66798b}td.wait{text-align:center;color:#788795}footer{margin-top:14px;font-size:14px;color:#576b80}
</style>
<main><header><b>SODA-D  /  30% 训练池</b>
<h1>交通小目标检测 · 统一实验对照</h1>
<p>种子 @SEED@　·　第 @EPOCH@ 轮末　·　@STEPS@ 次参数更新　·　原图级 A 组评测</p>
<p>3,344 张训练原图　/　72,760 张切片　/　512 张开发原图　/　510 个极小目标</p></header>
<section><h2>基线与改动的实测分数</h2><table id="score"></table>
<p>待测表示此轮尚未取得匹配记录。Y11 和 YP2 共用预训练前 17 层。BUTR 为本地动态查询版。跨模型差距包含预训练和训练配方的影响。</p></section>
<section><h2>逐项增减</h2><p>左侧模型减右侧模型，单位为 AP 点。先相减再四舍五入。颜色仅表示方向。</p><table id="pairs"></table></section>
<section><h2>按类别检查收益与退化</h2>
<div class="choices"><select aria-label="实验组" id="left"></select>减<select aria-label="对照组" id="right"></select></div>
<table id="cls"></table>
<p>这里是各类别全尺度 AP。开发集没有极小自行车标注，极小目标 AP 不包含该类。</p></section>
<footer>仅供筛选。固定 800 像素切片、650 像素步长、有效批量 16。转换标注未包含官方忽略区。历史 5,017 张验证图分数不纳入本表。单次正差值不能证明稳定收益。</footer></main>
<script>
const data=@DATA@,pairs=@PAIRS@, keys=['AP','AP50','AP75','APeS'], names=['行人','骑行者','自行车','摩托车','车辆','交通标志','交通信号灯','交通摄像头','警示锥'];
const el=id=>document.getElementById(id), header=a=>'<tr>'+a.map(k=>'<th>'+k+'</th>').join('')+'</tr>';
const cell=(x,d=false)=>'<td class="'+(d?(x>0?'up':x<0?'down':''):'')+'">'+(d&&x>0?'+':'')+x.toFixed(3)+'</td>';
const pending='<td class="wait" colspan="4">待测</td>';
const cols=['AP','AP50','AP75','极小目标 AP'];
const all=Array.from(new Set(['G0','Y11','YP2','BUTR','G3v','G3o','H11','G3m','Q300','BG25','G1','G2',...Object.keys(data)]));
el('score').innerHTML=header(['模型',...cols])+all.map(m=>'<tr><td>'+m+'</td>'+(data[m]?keys.map(k=>cell(data[m][k])).join(''):pending)+'</tr>').join('');
el('pairs').innerHTML=header(['对照及因素',...cols.map(k=>'Δ'+k)])+pairs.filter(([x,y])=>all.includes(x)&&all.includes(y)).map(([x,y,n])=>'<tr><td>'+x+' − '+y+'<small>'+n+'</small></td>'+(data[x]&&data[y]?keys.map(k=>cell(data[x][k]-data[y][k],true)).join(''):pending)+'</tr>').join('');
for(let k of ['left','right']){el(k).innerHTML=Object.keys(data).map(m=>'<option>'+m+'</option>').join('');el(k).onchange=update}
if(data.G3o)el('left').value='G3o';if(data.G0)el('right').value='G0';
function update(){let x=el('left').value,y=el('right').value;if(!x||!y)return;
el('cls').innerHTML=header(['类别',x,y,'差值'])+names.map((n,i)=>{let a=data[x].classes[i],b=data[y].classes[i];return '<tr><td>'+n+'</td>'+cell(a)+cell(b)+cell(a-b,true)+'</tr>'}).join('')}
update();
</script></html>"""
    for key,value in dict(SEED=seed,EPOCH=epoch,STEPS=f'{4548*epoch:,}',DATA=json.dumps(data),
                          PAIRS=json.dumps(pairs,ensure_ascii=False)).items():
        html=html.replace('@'+key+'@',str(value))
    dest.write_text(html,encoding='utf8')
