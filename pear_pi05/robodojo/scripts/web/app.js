"use strict";
(() => {
const input = window.ASYNC_RESULTS;
if (!input) return;
const {results:r,table:cases,video:clips,training:T,files,protocol,model,cache} = input;
const $ = (q,p=document) => p.querySelector(q);
const $$ = (q,p=document) => Array.from(p.querySelectorAll(q));
const html = (q,txt) => { $(q).innerHTML=txt; };
const N = n => n==null ? "—" : n.toLocaleString("en-US");
const F = (x,k=2) => x==null ? "—" : Number(x).toFixed(k);
const pct = x => x==null ? "—" : F(x)+"%";
const signed = x => x==null ? "—" : (x>0 ? "+" : "")+F(x);
const color = x => x>0 ? "positive" : x<0 ? "negative" : "";
const labels={
 "task_outside_recipe":["清单外任务","公开的 PEAR 第三阶段训练清单中，没有这些任务。其他预训练数据和 π0.5 的训练覆盖情况需分开判断。"],
 "listed_layout":["清单内布局","PEAR 训练清单列出了相同的机器人、任务、布局集和布局编号。仅凭清单无法确认每个画面或梯度更新。"],
 "listed_task_other_layout":["同任务 · 其他布局","PEAR 训练清单包含该任务，但未列出当前布局编号。样本很少，单列供核对，不据此估计泛化能力。"]
};
const groups=Object.keys(labels);
const scenario={
 A:["原生 π0.5","仅用当前三路图像、14 维关节状态和指令。"],
 D:["异步前缀","推理时持续发布已计算的 hidden，动作策略重规划时读取。"],
 E:["仅在结束时发布","与 D 共用权重，等待自然结束才发布新条件。动作仍继续执行。"]
};
const modes=["D","A","E"];
const dims={"Generalization":"场景泛化","Precision":"精细操作","Memory":"记忆","Long-Horizon":"长程任务","Open":"开放任务"};
const demo={standard_demo_task:"示范同任务",randomized_demo_family:"示范同任务族",no_public_demo_match:"无对应示范"};
const camera={head:"头部相机",left_wrist:"左腕",right_wrist:"右腕"};
const names={
 general_pickup:"通用抓取", align_blocks:"对齐积木",stack_blocks:"堆积木",stack_bowls:"叠碗",push_T:"推动 T 形块",pack_objects_into_box:"物品装箱",fold_clothes:"叠衣服",hang_mugs:"挂马克杯",make_toast:"制作吐司",pour_liquid_into_cup:"向杯中倒液体",sort_nesting_dolls_by_size:"套娃按大小排序",store_laptop_and_headphones:"收纳电脑与耳机",sweep_blocks:"清扫积木",arrange_largest_number:"排列最大数",fasten_screws:"拧螺丝",build_tower:"搭塔",deposit_coin:"投币",plug_in_charger:"插充电器",insert_key:"插钥匙",insert_tubes:"插管",play_Xylophone:"敲木琴",pour_balls_into_vase:"往花瓶倒球",cover_blocks:"遮挡后按颜色揭开",press_by_number:"按数字操作",swap_blocks:"交换积木",swap_T:"交换 T 形块",match_and_pick_from_conveyor:"传送带匹配抓取",imitate_sorting_sequence:"模仿排序顺序",play_stacking_toy:"堆叠玩具",classify_objects:"物体分类",fill_pen_holder:"装满笔筒",play_tic_tac_toe:"井字棋",organize_table:"整理桌面",fill_egg_holder:"装鸡蛋",put_bottles_into_dustbin:"丢弃瓶子",make_kong:"制作填食玩具",stack_blocks_by_language:"按指令堆积木",solve_equation:"解算式",classify_objects_by_language:"按指令分类",pick_from_conveyor_by_image:"按图抓取传送带物品",store_tools_in_toolbox:"收纳工具",pour_by_language:"按指令倾倒"
};
const title = t => (names[t.replace(/_random$/,"")] || t) + (t.endsWith("_random")?" · 随机":"");
const state={g:groups[0], tab:"results", sensitivity:false, sort:"natural", seed:"any", filter:"", dim:"all", unit:"base", cam:"head", clip:0};
const stat = () => r.strata[state.g];
const btn=(action,val,txt,on=false)=>`<button data-act="${action}" data-value="${val}" aria-pressed="${on}">${txt}</button>`;
const link=(name,txt)=>files.includes(name)?`<a class="download" href="./raw/${name}" download>${txt||name}<span>↓</span></a>`:"";
const by=(a,fn)=>a.reduce((set,v)=>{(set[fn(v)]??=[]).push(v);return set;},{});
const sum=(a,fn)=>a.reduce((s,v)=>s+fn(v),0);
const badge=m=>`<span class="badge m-${m}">${m}</span>`;
const at=()=>clips.map((x,i)=>({...x,i})).filter(x=>x.pear_group===state.g);
const lead=(small,h,txt="")=>`<div class="heading"><div><span class="over">${small}</span><h2>${h}</h2></div>${txt}</div>`;
const gap=x=>`<div class="empty">${x}</div>`;
const fact=(t,v,f="")=>`<div><dt>${t}</dt><dd>${v}</dd>${f?`<p>${f}</p>`:""}</div>`;
const kv=(t,v)=>`<div class="kv"><span>${t}</span><strong>${v}</strong></div>`;
function intro(){
 const cv=r.coverage.D;
 const block= state.tab==="results" ? "异步推理能帮助双臂操作吗？" : state.tab==="replay" ? "看动作发生时，策略读到了什么" : state.tab==="method" ? "让动作专家边接收推理，边控制" : "每一次计分如何复核";
 const subtitle={results:"用冻结的 PEAR 提供推理前缀，在 RoboDojo 上检验它能否改善 π0.5 的闭环控制。", replay:"每条录像都能追溯到一次评测、一个布局和一份分块控制记录。",method:"慢速视觉推理与快速动作生成分别运行。保留原生策略的视觉反馈，只学习如何使用新增的推理信号。", records:"报告仅涵盖本机公开仿真布局。结果按 PEAR 公开训练清单分开，原生成功标志和阶段分各自统计。"};
 html("#intro",`<div class="lede"><span class="over"><i class="mark"></i> ARX X5 &nbsp; / &nbsp; ROBODOJO &nbsp; · &nbsp; ${state.tab.toUpperCase()}</span><h1>${block}</h1><p>${subtitle[state.tab]}</p></div>
 <div class="coverage"><div><p>D · 全套评测进度</p><strong>${N(cv.episodes)} <small>/ 6,300 局</small></strong></div>
 <svg viewBox="0 0 64 64" aria-hidden="true"><circle r="26" cx="32" cy="32" fill="none" stroke="#dce6e4" stroke-width="5"/><circle r="26" cx="32" cy="32" fill="none" stroke="var(--teal)" stroke-width="5" pathLength="100" stroke-dasharray="${cv.episodes/63} 100" transform="rotate(-90 32 32)"/></svg>
 <small>${cv.groups} / 162 组已核验 · 42 项任务 · 3 个布局种子</small></div>`);
 const show=["replay","results"].includes(state.tab);
 $("#scope").hidden=!show;
 html("#scope",show?`<div class="scope-head"><strong>按 PEAR 训练暴露查看</strong><a class="quiet" href="#records">划分依据 ↗</a></div>
 <div class="scope-options">${groups.map((g,i)=>btn("scope",g,`<span class="id">0${i+1}</span><b>${labels[g][0]}</b><small>D 已核验 ${N(r.strata[g].methods.D.n)} 局</small>`,state.g===g)).join("")}</div>
 <p class="hint">${labels[state.g][1]}</p>`:"");
 $("footer #stamp").textContent="数据快照 · "+input.timestamp;
 $$("nav a").forEach(a=>a.setAttribute("aria-current",a.hash==="#"+state.tab?"page":"false"));
}
function spot(g){
 const v=at()[0];
 if(!v)return gap("本分层暂无可核验录像。");
 return `<a class="preview" data-preview="${v.i}" href="#replay"><img src="${v.folder}/head.jpg" alt="${title(v.task)}头部相机首帧">
 <span class="play"><svg viewBox="0 0 24 24" aria-hidden="true"><path fill="currentColor" d="M7 4L20 12L7 20Z"/></svg></span>
 <span class="caption">${badge(v.method)}<strong>${title(v.task)}</strong><span>回放 ↗</span></span></a>`;
}
function metricsPanel(){
 const s=stat(),p=state.sensitivity?s.sensitivity:s.methods;
 return `<section class="panel compare">${lead("01 / PERFORMANCE",labels[state.g][0],`<div class="seg">${btn("sensitive",0,"主结果",!state.sensitivity)}${btn("sensitive",1,"排除物理报错任务",state.sensitivity)}</div>`)}
 <div class="compare-grid"><div class="overview">
 <div class="m-head"><span>方法</span><span>整局成功率</span><span>成功 / 局数</span><span>阶段分</span></div>
 ${modes.map(m=>`<div class="m-row m-${m}"><div>${badge(m)}<b>${scenario[m][0]}</b></div>
 <strong>${p[m].n?pct(p[m].sr_pct):"—"}</strong>
 <span>${p[m].n?N(p[m].successes)+" / "+N(p[m].n):"暂无数据"}</span>
 <b>${F(p[m].score)}</b></div>`).join("")}
 <p class="fine">整局成功由任务原生判定。阶段分按 0 至 100 计，保留部分完成的贡献。各方法覆盖量不同，差异请看下方同布局比较。</p>
 </div>${spot()}</div>
 <div class="warning">${state.sensitivity?"本节与下方配对表已排除":"主结果保留原生计分。物理插件报错涉及"}${s.physics_tasks.length? s.physics_tasks.length+" 个任务族（含对应随机版），包括"+s.physics_tasks.map(x=>title(x)).join("、")+"。":" 0 个已核验任务族。"}${state.sensitivity?"其余章节继续列出完整样本。":"可切换查看排除后的敏感性分析。"}示例视频按成败挑选，不能代替统计。</div>
 <div class="paired">${["A","E"].map(m=>pairCard(m,(state.sensitivity?s.paired_sensitivity:s.paired)[m])).join("")}</div>
 </section>`;
}
function openingCheck(t){
 if(!t?.n)return '<p>双方首步均用空条件且可核实噪声和批内位置一致的配对暂无记录。</p>';
 return `<p class="opening">首步均为空条件、噪声键与批内位置可核对且相同的 ${N(t.n)} 对中，三路录像首帧解码后完全相同的有 ${N(t.same_decoded_opening)} 对。把每路首帧缩到 20 × 15 个色块，三路 RGB 平均绝对差的中位数为 ${F(t.block_mae.p50,2)}，量程 0 至 255。录像经过有损压缩，无法还原原始输入的逐像素差异。</p>
 ${t.logged?`<p>每批只记录了第一个通道的完整首步目标。可核对的 ${N(t.logged)} 对中，${N(t.same_command)} 对完全相同。按每对布局计算原生目标的均方根差，再取中位数，十二个关节为 ${F(t.joint_rms.p50,6)}，两个夹爪为 ${F(t.gripper_rms.p50,6)}。首次调用时尚未使用推理条件，首步差异不能归于推理前缀。</p>`:""}`;
}
function pairCard(m,d){
 const heading=`<div class="pair-head">${badge("D")}<span>vs</span>${badge(m)}<b>${m==="A"?"接入推理前缀后":"改为中途发布后"}</b></div>`;
 if(!d?.n)return `<div>${heading}<p class="hint">本分层暂无已核验的同布局配对。</p></div>`;
 const ci=d.interval?.sr_pp;
 const uncertainty=ci?`任务聚类 95% 区间 [${signed(ci[0])}, ${signed(ci[1])}] 个百分点。${ci[0]<=0&&ci[1]>=0?"区间包含 0。":""}`:"任务族少于 5 个，不估计聚类区间。";
 const win=signed(d.delta_pp);
 return `<div>${heading}<div class="delta"><strong class="${color(d.delta_pp)}">${win}</strong> 个百分点 <span>阶段分 ${signed(d.delta_score)}</span></div>
 <p>${N(d.n)} 个共同布局 · ${d.tasks} 个任务族</p>
 <div class="duo">D &nbsp; ${d.D_successes}/${N(d.n)} · ${pct(d.D_sr)} <span>${m} &nbsp; ${d.ref_successes}/${N(d.n)} · ${pct(d.ref_sr)}</span></div>
 <div class="balance" title="仅 D 成功、都成功、都失败、仅对照成功">${[d.wins,d.both_success,d.both_fail,d.losses].map(n=>`<i style="width:${100*n/d.n}%"></i>`).join("")}</div>
 <div class="duo"><b>仅 D 成功 ${N(d.wins)}</b><span>同结果 ${N(d.both_success+d.both_fail)}</span><b>仅 ${m} 成功 ${N(d.losses)}</b></div>
 <p class="fine">${uncertainty}</p>
 ${Object.entries(d.by_seed||{}).map(([seed,v])=>`<p><b>布局种子 ${seed}</b> · ${N(v.n)} 对 · D 成功 ${N(v.D_successes)} 局，${m} 成功 ${N(v.ref_successes)} 局 · ${signed(v.delta_pp)} 个百分点</p>`).join("")}
 ${d.by_seed?.["1"]&&state.g==="task_outside_recipe"?'<p>种子 0 覆盖清单外全部任务。种子 1 和 2 为追加的重点任务复查，任务组成不同，合计差值受样本权重影响。</p>':""}<details><summary>核对配对条件</summary>
 <p>共同成功 ${d.both_success} 局，共同失败 ${d.both_fail} 局。机器人、任务变体、布局种子、布局编号与文件 SHA-256 相同。${d.noise_recorded?`首个噪声键及批内位置一致 ${N(d.same_first_noise)} / ${N(d.noise_recorded)} 个可核验配对。`:""}${d.n>d.noise_recorded?`有 ${N(d.n-d.noise_recorded)} 个配对缺少首个噪声键的原始记录，无法核验。`:""}首个完整动作批次散列一致的配对有 ${N(d.same_first_action_batch)} / ${N(d.n)}。散列按整批比较，单个通道的微小差异也会改变整批散列。真实并发次序与物理模拟仍有波动。</p>${openingCheck(d.opening)}</details></div>`;
}
function rowset(){
 const rows=cases.filter(c=>c.pear_group===state.g && (state.seed==="any"||c.seed===Number(state.seed)) && (state.dim==="all"||c.dim===state.dim));
 const subset=Object.entries(by(rows,c=>c[state.unit])).map(([id,rows],index)=>{
  const item={id,index,rows,dim:rows[0].dim};
  for(const m of modes){
   const v=rows.map(x=>x[m]).filter(Boolean);
   const n=sum(v,x=>x.n),wins=sum(v,x=>x.successes);
   item[m]=n?{n,wins,pct:100*wins/n,score:sum(v,x=>x.score*x.n)/n,flagged:v.some(x=>x.flagged)}:null;
  }
  return item;
 });
 const filtered=subset.filter(c=>(title(c.id)+c.id+c.dim+dims[c.dim]).toLowerCase().includes(state.filter.toLowerCase().trim()));
 if(state.sort!=="natural") filtered.sort((a,b)=> {
  const [m,f]=state.sort.split("-");
  const missing=Number(!a[m])-Number(!b[m]);
  return missing || ((f==="low"?1:-1)*((a[m]?.pct??0)-(b[m]?.pct??0))) || a.index-b.index;
 });
 return filtered;
}
function taskTable(){
 const items=rowset();
 const tCell=(v,m)=>v?`<div class="bar m-${m}"><b>${pct(v.pct)}</b><span>${v.wins} / ${v.n}</span><div><i style="width:${v.pct}%"></i></div></div>`:"—";
 $("#count").textContent=items.length+(state.unit==="base"?" 个任务族":" 个任务配置");
 html("#taskrows",items.map(v=>`<tr><td><b>${title(v.id)}</b> ${stat().physics_tasks.includes(v.rows[0].base)?'<span class="alert" title="该任务族出现过物理插件报错">!</span>':""}<code>${v.id}</code><small>${dims[v.dim]} · ${[...new Set(v.rows.map(x=>demo[x.public_demo_match]))].join(" / ")}</small></td>
 ${modes.map(m=>`<td>${tCell(v[m],m)}</td><td>${F(v[m]?.score,1)}</td>`).join("")}</tr>`).join("")||'<tr><td colspan="7">没有符合条件的任务</td></tr>');
}
function selector(key,title,values,current){
 return `<label>${title} <select data-select="${key}">${Object.entries(values).map(([v,t])=>`<option value="${v}" ${v===current?"selected":""}>${t}</option>`).join("")}</select></label>`;
}
function taskSection(){
 return `<section class="panel" id="tasks">${lead("02 / TASKS","逐任务记录",'<span id="count"></span>')}
 <div class="filters"><input type="search" aria-label="查找任务" placeholder="搜索任务中文名或 ID" id="query">
 ${selector("unit","合并方式",{base:"按任务族",task:"分常规与随机"},state.unit)}
 ${selector("dim","能力",{all:"全部维度",...dims},state.dim)}
 ${selector("seed","布局种子",{any:"全部","0":"0","1":"1","2":"2"},state.seed)}
 ${selector("sort","排序",{natural:"官方顺序","D-high":"D 成功率降序","D-low":"D 成功率升序","A-high":"A 成功率降序","E-high":"E 成功率降序"},state.sort)}</div>
 <div class="scroll task-scroll" role="region" aria-label="逐任务表，可以横向和纵向滚动" tabindex="0"><table class="task"><thead><tr><th>任务 / 示范对应情况</th>${modes.map(m=>`<th>${badge(m)} 成功率</th><th>阶段分</th>`).join("")}</tr></thead><tbody id="taskrows"></tbody></table></div>
 <p class="fine">仅显示当前训练暴露分层。横线表示暂无核验样本，0% 表示有记录且无成功。感叹号标出物理诊断涉及的任务族。示范对应情况按适配器使用的公开数据任务名核对。筛选只影响本表。</p></section>`;
}
function coverageGap(){
 const t=r.training_support, q=stat().online_support?.D;
 if(!t||!q?.n)return "";
 const a=stat().methods.D;
 return `<h3>训练条件与闭环条件之间的差异</h3>
 <div class="scroll"><table class="times"><thead><tr><th>来源</th><th>空条件比例</th><th>非空样本</th><th>已消费 token · P50 / P95</th><th>仿真年龄 · P50 / P95</th></tr></thead><tbody>
 <tr><td>示范 × 实测时序，随机丢弃前</td><td>${pct(t.before_dropout_empty_pct)}</td><td>${N(t.nonempty)}</td><td>${F(t.tokens.p50,0)} / ${F(t.tokens.p95,0)}</td><td>${F(t.age_sim_s.p50)} / ${F(t.age_sim_s.p95)} 秒</td></tr>
 <tr><td>D · 当前分层闭环调用</td><td>${pct(100*a.empty_chunks/a.replans)}</td><td>${N(q.n)}</td><td>${F(a.timing.tokens.p50,0)} / ${F(a.timing.tokens.p95,0)}</td><td>${F(a.timing.age_sim_s.p50)} / ${F(a.timing.age_sim_s.p95)} 秒</td></tr>
 </tbody></table></div><p class="fine">训练配对中最长前缀为 ${N(t.max_k)} token，观察年龄为 ${F(t.min_age_s,1)}–${F(t.max_age_s,1)} 仿真秒。额外施加 20% 随机丢弃后，训练空条件比例期望约为 ${pct(t.expected_empty_pct)}。闭环有 ${N(q.longer)} 次读取了更长的前缀，${N(q.older)} 次观察更旧，${N(q.younger)} 次观察更新。超出其中任一范围的非空调用占 ${pct(100*q.either/q.n)}。这项检查只描述输入分布，长度指已消费的序列长度，实际向量窗口始终最多 32 个 token。</p>`;
}
function completionCounts(){
 const included=["D","E"].filter(m=>stat().methods[m].n);
 if(!included.length)return "";
 return `<h3>推理轮次与结束状态</h3>
 <div class="scroll"><table class="times"><thead><tr><th>方法</th><th>已启动轮数</th><th>自然结束</th><th>预算截断</th><th>未记录结束</th><th>至少一次使用条件</th></tr></thead><tbody>
 ${included.map(m=>{const v=stat().methods[m];return `<tr><td>${badge(m)}</td><td>${N(v.rounds)}</td><td>${N(v.natural_count)}</td><td>${N(v.truncations)}</td><td>${N(v.rounds-v.natural_count-v.truncations)}</td><td>${N(v.conditioned_actions_episodes)} / ${N(v.n)} 局</td></tr>`;}).join("")}
 </tbody></table></div><p class="fine">轮次按通道计数。回合结束、通道退出或环境重置时，当前推理可能还在进行。没有记录到结束事件的轮次不算自然结束，也不算用完预算。上表中的自然结束时长只覆盖实际完成的轮次，可能偏向较短推理。</p>`;
}
function timing(){
 const d=stat().methods.D;
 const times=[["action_latency_s","从观测到首步完成"],["service_latency_s","从观测到策略返回"],["age_wall_s","快照年龄 · 墙钟"],["age_sim_s","快照年龄 · 仿真"],["tokens","已消费推理 token 数"],["queue_s","推理排队"],["prefill_s","PEAR 输入处理"],["first_computed_s","从锚点到首个候选快照"],["publish_s","从锚点到首个发布"],["first_condition_s","回合开始到首次带条件动作完成"],["natural_s","从锚点到自然结束"],["success_sim_time_s","成功回合用时 · 仿真"],["success_wall_time_s","成功回合用时 · 墙钟"]];
 const table=`<div class="scroll"><table class="times"><thead><tr><th>事件</th>${modes.map(m=>`<th>${badge(m)} P50 / P95</th>`).join("")}</tr></thead>
 <tbody>${times.map(([k,t])=>`<tr><td>${t}</td>${modes.map(m=>{
  const v=stat().methods[m], u=v.timing?.[k]||v[k], w=k==="tokens"?0:2;
  return `<td>${u?F(u.p50,w)+" / "+F(u.p95,w)+' <small>n='+N(u.n)+'</small>':"—"}</td>`;
 }).join("")}</tr>`).join("")}</tbody></table></div>`;
 return `<section class="panel">${lead("03 / TIMING","推理结束前，动作有在执行吗？")}
 ${d.n?`<dl class="stats">${fact("D · 实际执行步数",N(d.steps),N(d.replans)+" 次动作块调用") +
 fact("用到推理条件的动作",N(d.conditioned_actions),N(d.conditioned_actions_episodes)+" 局至少使用一次") +
 fact("有后续快照佐证的动作",N(d.confirmed_actions),N(d.confirmed_actions_episodes)+" 局在推理途中执行")+
 fact("空条件调用比例",pct(100*d.empty_chunks/d.replans),N(d.empty_chunks)+" 次回退 · "+N(d.truncations)+" 次预算截断")}</dl>
 <p class="fine">D 选用未结束前缀后实际执行 ${N(d.prefix_actions)} 步。其中 ${N(d.confirmed_actions)} 步在同一轮更晚的一次未结束快照前完成，作为保守下界。观察到并发不能证明动作贡献，因果比较还需关注 D 和 E 的配对结果。</p><p class="fine">在 D 的空条件调用中，${N(d.empty_reasons.no_snapshot||0)} 次尚无快照，${N(d.empty_reasons.wrong_episode_or_lane||0)} 次回合或通道不匹配，${N(d.empty_reasons.out_of_order||0)} 次乱序，${N(d.empty_reasons.future_snapshot||0)} 次时间超前。服务异常触发的重跑单独留在调度日志里。</p>`:gap("D 尚无通过时序核验的回合。")}
 ${table}<p class="fine">除 token 数外，单位均为秒。P50 是中位数，P95 是第 95 百分位数，n 为有效记录数。时长按环境通道统计。墙钟计时涵盖实际服务竞争，仿真时间按每步 0.04 秒换算。仅自然结束的推理有结束时长，早期 A 部分记录缺少墙钟时间。</p>${completionCounts()}${coverageGap()}</section>`;
}
function schedule(){
 const p=stat().paired.E?.schedule;
 if(!p)return "";
 const col=(mode,s)=>`<tr><td>${badge(mode)}</td><td>${N(s.rounds)}</td><td>${F(s.rounds_per_1000_steps,2)}</td>
 <td>${N(s.natural_count)}</td><td>${N(s.conditioned_count)} / ${N(s.n)}</td>
 <td>${F(s.first_realization_s?.p50)}</td><td>${F(s.first_execution_s?.p50)}</td><td>${F(s.queue_s?.p50)}</td></tr>`;
 return `<section class="panel">${lead("D / E","同布局的实际推理调度")}
 <p class="text">在 ${N(p.both_started)} 对都启动推理的布局中，${N(p.same_first_anchor_step)} 对的第一个观察步相同，${N(p.same_first_sampling_seed)} 对采用相同的首轮采样种子。双方都算出首个候选快照的 ${N(p.both_computed)} 对中，${N(p.same_first_computed_payload)} 对的首个 hidden、掩码和 token 组合散列一致。</p>
 <div class="scroll"><table class="times"><thead><tr><th>方法</th><th>推理轮数</th><th>轮 / 千步</th><th>自然结束</th><th>使用条件的局数</th><th>首个候选</th><th>首次带条件执行</th><th>排队</th></tr></thead>
 <tbody>${col("D",p.D)}${col("E",p.E)}</tbody></table></div>
 <p class="fine">仅含共同布局。右三列是墙钟秒数的中位数，首个候选按推理轮计，首次带条件执行按有此事件的回合计。触发规则相同，物理进程、并发调度和后续动作会改变实际观测与等待时长。由此得到的差异适用于当前仿真调度。</p></section>`;
}
function seedPanel(){
 const v=stat().paired.A?.focus_seeds;
 if(!v)return "";
 const rows=["0","1","2","all"].map(k=>{
 const d=v[k];
 return `<tr><td>${k==="all"?"合计":"布局种子 "+k}</td><td>${N(d.n)}</td><td>${d.D_successes}</td><td>${d.ref_successes}</td><td>${signed(d.delta_pp)}</td><td>${signed(d.delta_score)}</td></tr>`;
 }).join("");
 return `<h3>在相同任务上复查三个布局种子</h3>
 <p class="text">选取前两个评测梯队中的 13 个清单外任务族，共 16 个任务配置。对每个布局种子都比较这同一组任务。追加评测在看到种子 0 结果后决定。</p>
 <div class="scroll"><table class="times"><thead><tr><th>分组</th><th>配对局数</th><th>D 成功</th><th>A 成功</th><th>成功率差（百分点）</th><th>阶段分差</th></tr></thead><tbody>${rows}</tbody></table></div>
 <p class="fine">差值均为 D 减 A。三个布局种子合计的任务聚类 95% 区间为 [${v.all.interval.sr_pp.map(x=>signed(x)).join(", ")}] 个百分点。种子 0 上的优势没有稳定复现。各行共用同一次训练得到的适配器。</p>`;
}
function demoPairs(){
 const lines=["A","E"].flatMap(m=>Object.entries(stat().paired[m]?.by_public_demo_match||{}).map(([kind,v])=>`<tr><td>${badge(m)}</td><td>${demo[kind]}</td>
 <td>${v.tasks}</td><td>${N(v.n)}</td><td>${N(v.D_successes)} / ${N(v.ref_successes)}</td><td class="${color(v.delta_pp)}">${signed(v.delta_pp)}</td><td>${signed(v.delta_score)}</td></tr>`));
 if(!lines.length)return "";
 return `<h3>在各类示范覆盖下对齐布局</h3><div class="scroll"><table class="times demo-pairs"><thead><tr><th>对照</th><th>适配器示范</th><th>任务族</th><th>配对局数</th><th>D 成功 / 对照成功</th><th>成功率差（百分点）</th><th>阶段分差</th></tr></thead>
 <tbody>${lines.join("")}</tbody></table></div><p class="fine">每行只比较同一 PEAR 暴露分层与同一示范类别的共同布局。差值为 D 减去该行对照，正值表示 D 更高。分组在评测开始后补充，仅作探索性分析。</p>`;
}
function strataDetail(){
 const d=stat().methods.D;
 if(!d.n)return "";
 const rows=(obj,labels)=>Object.entries(obj||{}).map(([key,v])=>`<div class="slice"><b>${labels[key]||key}</b><span>${N(v.successes)} / ${N(v.n)}</span><b>${pct(v.sr_pct)}</b><span>${F(v.score)}</span></div>`).join("");
 const key=`<div class="slice s-head"><span>分组</span><span>成功 / 局数</span><span>成功率</span><span>阶段分</span></div>`;
 return `<section class="panel">${lead("04 / BREAKDOWN","D 的任务覆盖与波动")}
 <div class="grid2"><div>${key}${rows(d.by_dim,dims)}${d.five_dimensions?`<p class="fine">五个维度等权时，成功率 ${pct(d.five_dimensions.sr_pct)}，阶段分 ${F(d.five_dimensions.score)}。开放维度仅含清单外的六项任务。</p>`:""}</div>
 <div>${key}${rows(d.by_seed,{0:"布局种子 0",1:"布局种子 1",2:"布局种子 2"})}${d.layout_seed_sd?`<p class="fine">三个布局种子间成功率的样本标准差为 ${F(d.layout_seed_sd.sr_pct)} 个百分点，阶段分标准差为 ${F(d.layout_seed_sd.score)}。训练种子只有一个。</p>`:""}</div></div>
 <h3>按适配器的公开示范划分</h3><div>${key}${rows(d.by_public_demo_match,demo)}</div>
 <p class="fine">公开示范同任务、同族随机场景、没有对应示范分别统计。此处描述适配器数据覆盖，无法排除动作专家预训练中的其他暴露。</p>${demoPairs()}${seedPanel()}</section>`;
}
function renderResults(){
 html("#page",metricsPanel()+taskSection()+timing()+schedule()+strataDetail());
 $("#query").value=state.filter; taskTable();
}
const clipID = v => [v.task,v.seed,v.layout_id,v.layout_sha256].join(":");
const condition = v => v.tokens==null?"空条件":v.end?"自然结束":v.trunc?"预算截断":"未结束前缀";
function videoSrc(v){
 const p=v.folder+"/"+state.cam;
 return `<video aria-label="${camera[state.cam]} · ${title(v.task)}" id="movie" controls playsinline muted preload="metadata" poster="${p}.jpg">
  <source src="${p}.mp4" type="video/mp4"><source src="${p}.webm" type="video/webm">
  请从 movies 目录打开视频。</video>`;
}
function replay(t=0,play=false,rate=1){
 const available=at();
 if(!available.length){html("#page",gap("这个分层还没有已核验视频。"));return;}
 let v=available.find(x=>x.i===state.clip) || available[0];
 state.clip=v.i;
 const all=Object.values(by(available,clipID));
 const options=available.filter(x=>clipID(x)===clipID(v));
 const timeline=v.segments.map(s=>`<button class="chunk ${s.tokens==null?"blank":s.end?"end":"mid"}" data-act="jump" data-value="${s.step}"
 title="第 ${s.step} 步 · ${condition(s)}${s.tokens==null?"":" · "+s.tokens+" token"}" style="width:${100*s.n/v.steps}%" aria-label="跳到第 ${s.step} 步"></button>`).join("");
 html("#page",`<section class="panel player">${lead("REPLAY / "+labels[state.g][0],title(v.task),`<div class="seg">${Object.entries(camera).map(([k,l])=>btn("camera",k,l,k===state.cam)).join("")}</div>`)}
 <div class="player-layout"><div><div class="film">${videoSrc(v)}</div>
 <div class="timeline">${timeline}<i id="playhead"></i></div>
 <div class="legend"><span class="blank">空条件</span><span class="mid">推理前缀</span><span class="end">自然结束</span><b id="clock"></b></div>
 <div id="segment" aria-label="当前动作块"></div></div>
 <aside><h3>同一布局切换方法</h3><div class="seg methods">${options.map(x=>btn("clip",x.i,x.method+" · "+scenario[x.method][0],x.i===v.i)).join("")}</div>
 <div class="verdict"><span class="${v.success?"positive":"negative"}">${v.success?"整局成功":"未完成"}</span><b>阶段分 ${F(100*v.score,1)}</b></div>
 <code>${v.task}</code>${kv("布局种子 / 布局编号",v.seed+" / "+v.layout_id)}
 ${kv("仿真时长",F(v.sim_time_s)+" 秒") +kv("墙钟时长",v.wall_time_s==null?"未记录":F(v.wall_time_s)+" 秒") +kv("执行动作 / 重规划",N(v.steps)+" / "+N(v.chunks))+
 kv("读取推理条件的动作",N(v.conditioned_actions)) +kv("有后续快照佐证的动作",N(v.confirmed_actions))}
 <p class="fine">点击时间轴跳到动作块起点。切换视角或同布局方法时保留仿真时刻，超出片长则停在末帧。${v.physics_message?"本组出现物理插件报错。":""}</p>
 <a class="download" download="${v.method}_${v.key}_${v.layout_id}_${state.cam}.mp4" href="${v.folder}/${state.cam}.mp4">保存原始 MP4 ↘</a>
 <details><summary>核验散列</summary><small>布局文件 SHA-256</small><code>${v.layout_sha256}</code><small>相机 MP4 SHA-256</small><code>${v.mp4_sha256[state.cam]}</code></details></aside></div>
 </section><section class="panel">${lead("EPISODES","本分层示例",`<span class="fine">${all.length} 个布局 · ${available.length} 条轨迹</span>`)}
 <div class="clip-list">${all.map(vs=>`<button data-act="case" data-value="${vs[0].i}" aria-pressed="${clipID(vs[0])===clipID(v)}"><img loading="lazy" src="${vs[0].folder}/head.jpg" alt=""><div><b>${title(vs[0].task)}</b><small>种子 ${vs[0].seed} · 编号 ${vs[0].layout_id}</small><p>${vs.map(c=>c.method+(c.success?" 成功":" 未完成")).join(" / ")}</p></div></button>`).join("")}</div>
 <p class="fine">示例优先展示相同布局出现不同结果的完整回合，并尽量同时覆盖成功和未完成的情况。原始视频与浏览器备用格式均为 640 × 480，按仿真时间每秒 25 帧播放。各视角共用同一份动作记录。<a href="raw/video_manifest.json" download>下载视频和轨迹索引 ↓</a></p></section>`);
 const player=$("#movie");
 let previous=-1;
 function update(){
  const step=Math.min(v.steps,Math.floor(player.currentTime*25+0.001));
  const c=v.segments.find(s=>s.step+s.n>step)||v.segments.at(-1);
  $("#playhead").style.left=100*step/v.steps+"%";
  $("#clock").textContent="第 "+step+" / "+v.steps+" 步";
  if(c.step===previous)return;
  previous=c.step;
  html("#segment",`<div class="chunk-detail"><span>控制步 ${c.step}–${c.step+c.n-1}</span><b>${v.method==="A"?"原生动作策略":condition(c)}</b>
  <span>${c.tokens==null?(v.method==="A"?"未接入 PEAR":"无可用快照"):"已消费 "+N(c.tokens)+" token"}</span></div>
  <p class="fine">${c.tokens==null?"使用当前相机、关节和指令生成动作。":"第 "+c.rid+" 轮，锚点在第 "+c.obs+" 步。重规划时快照已过去 "+F(c.age)+" 仿真秒，使用最近 "+Math.min(32,c.tokens)+" 个 token 的 hidden。"}</p>`);
 }
 player.addEventListener("timeupdate",update);
 player.addEventListener("seeked",update);
 player.addEventListener("loadedmetadata",()=>{
  player.playbackRate=rate;
  if(t>0)player.currentTime=Math.min(t,(v.steps-.01)/25);
  if(play&&t<v.steps/25)player.play().catch(()=>{});
  update();
 });
 player.addEventListener("error",()=>$("#segment").textContent="浏览器无法解码此视频，可下载原始 MP4。");
 update();
}
function curve(){
 const vals=T.history;
 if(!vals?.length)return gap("留出验证尚无记录。");
 const base=vals[0].empty_mse;
 const data=vals.map(v=>({x:v.step,y:100*(v.conditioned_mse/base-1)}));
 const low=Math.floor(Math.min(-1,...data.map(v=>v.y))),high=Math.ceil(Math.max(1,...data.map(v=>v.y)));
 const x=s=>56+692*s/30000, y=e=>24+194*(high-e)/(high-low);
 const highlight=T.deployment?.step;
 const lines=[high,(high+low)/2,low].filter(v=>Math.abs(y(v)-y(0))>16);
 return `<div class="graph"><svg viewBox="0 0 780 260" role="img" aria-label="每一千步的条件速度误差相对空条件的百分比变化，低于零较好">
 ${[0,...lines].map(t=>`<text x="45" y="${y(t)+4}" text-anchor="end">${F(t,1)}%</text>
 <path d="M56 ${y(t)}H748" stroke="${t===0?"#a46629":"#dce5e1"}" stroke-dasharray="${t===0?"5 4":"none"}"/>`).join("")}
 ${[0,5000,10000,15000,20000,25000,30000].map(t=>`<text x="${x(t)}" y="247" text-anchor="middle">${t?t/1000+"k":"0"}</text>`).join("")}
 <polyline fill="none" stroke="var(--teal)" stroke-width="2.5" points="${data.map(v=>x(v.x)+","+y(v.y)).join(" ")}" />
 ${data.map(v=>`<circle tabindex="0" data-check="${v.x}" cx="${x(v.x)}" cy="${y(v.y)}" r="${v.x===highlight?6:4}" fill="${v.x===highlight?"#c06d2a":"var(--teal)"}"><title>${N(v.x)} 步 · ${signed(v.y)}%</title></circle>`).join("")}
 </svg></div><div class="kv"><span id="point"></span><small>横轴为优化步数 · 负值较优</small></div>`;
}
function point(step){
 const v=T.history.find(x=>x.step===+step);
 if(v) $("#point").textContent=N(v.step)+" 步 · MSE "+F(v.conditioned_mse,8)+" · 相对空条件 "+signed(100*(v.conditioned_mse/v.empty_mse-1))+"%";
}
function probes(){
 const p=T.probes;
 if(!p)return gap("固定部署权重后才执行条件替换检查。");
 const labels={matched:"原始推理前缀",empty:"完全空条件",other_task:"长度相同的其他任务",age_with_zero_features:"保留年龄及掩码，特征清零",prefill_into_D:"将 prefill 输入 D"};
 const ci=T.probe_intervals;
 const detail=ci?`<h3>正确前缀与替换条件的误差差异</h3>
 <p>按 ${N(ci.task_clusters)} 个示范任务整组重采样 ${N(ci.resamples)} 次。每个任务留出一条轨迹，保留轨迹内所有配对及原先的异任务替换。下表的正值表示正确前缀的误差更低。</p>
 <div class="scroll"><table><thead><tr><th>比较条件</th><th>误差降幅</th><th>描述性 95% 区间</th><th>正确前缀较好的任务</th></tr></thead><tbody>
 ${Object.entries(ci.vs).map(([key,v])=>`<tr><td>${labels[key]}</td><td>${F(v.relative_reduction_pct,3)}%</td><td>${v.task_cluster_interval_pct.map(x=>F(x,3)+"%").join(" 至 ")}</td><td>${N(v.lower_mse_tasks)} / ${N(ci.task_clusters)}</td></tr>`).join("")}</tbody></table></div>
 <p class="fine">${ci.vs.other_task.task_cluster_interval_pct[0]<=0 && ci.vs.other_task.task_cluster_interval_pct[1]>=0?"异任务替换的区间跨过零。这组示范不足以确认正确任务内容带来了额外收益。":""}这 ${N(ci.task_clusters)} 个示范条目没有对应 PEAR 第三阶段的两项任务，其中一项拼字示范没有对应的评测任务。</p>`:"";
 return `<p>同一批留出示范共 ${N(p.pairs)} 个可用配对。固定当前图像、关节、指令、快照年龄和噪声，只改变条件。使用与挑选权重不同的噪声序列。</p>
 <div class="scroll"><table><thead><tr><th>条件</th><th>速度 MSE ↓</th><th>相对空条件</th></tr></thead><tbody>
 ${Object.entries(labels).map(([key,t])=>`<tr><td>${t}</td><td>${F(p.mse[key],8)}</td><td>${signed(100*(p.mse[key]/p.mse.empty-1))}%</td></tr>`).join("")}</tbody></table></div>
 <p class="fine">这是选权重后的离线诊断，和选权重共用同一示范划分。最后一行沿用 D 适配器，不能当作独立训练的 B 基线。离线误差没有直接的成功率含义。</p>${detail}`;
}
function alignment(){
 const reports=Object.entries(input.replay||{}).filter(([_,v])=>v?.windows?.["1024"]?.step_vs_cached);
 if(!reports.length)return "";
 const table=reports.map(([part,rec])=>{
  const cells=Object.entries(rec.windows).map(([k,x])=>`<tr><td>${k}</td><td>${N(x.correct.count)}</td><td>${F(x.correct.mean_cos,5)} / ${F(x.correct.min_cos,5)}</td><td>${F(x.step_vs_cached.mean_cos,5)} / ${F(x.step_vs_cached.min_cos,5)}</td><td>${x.correct.below_095} / ${x.step_vs_cached.below_095}</td><td>${F(x.minus_one.mean_cos,3)} / ${F(x.plus_one.mean_cos,3)}</td></tr>`).join("");
  return `<h3>${part==="val"?"留出示范":"训练示范"} · ${rec.keys.length} 个锚点</h3><div class="scroll"><table class="times"><thead><tr><th>已消费 token</th><th>有效向量</th><th>整段重放 · 均值 / 最小</th><th>逐步重算 · 均值 / 最小</th><th>低于 0.95 的向量数¹</th><th>错位 −1 / +1 均值</th></tr></thead><tbody>${cells}</tbody></table></div><p class="fine">追加后续 32 个 token 后，前 1,024 个位置的相对 L2 差为 ${rec.append_future.relative_l2.toPrecision(3)}。替换第 256 个位置之后的 token 后，前 256 个位置的相对 L2 差为 ${rec.swap_future.relative_l2.toPrecision(3)}。</p>`;
 }).join("");
 return `<section class="panel">${lead("04 / CAUSALITY","缓存和逐步生成是否对齐？")}
 <p>从有完整记录且自然结束、连续消费至少 1,056 个 token 的示范锚点中选取样本。将当时的图像和已生成 token 再次输入冻结 PEAR，分别比较整段因果重放、带混合注意力缓存逐步重算和前后错开一个位置的结果。表中是各向量相对原始缓存的余弦相似度。</p>
 ${table}<p class="fine">¹ 前后两个计数依次对应整段重放和逐步重算。不同批次和 BF16 计算路径可能产生数值差异，低相似度位置保留在表中。训练与评测的特征均取自逐步生成路径。本抽查只针对这些可重放锚点。</p>${input.origin?`<div class="info">针对逐步重算中相似度最低的样本，恢复原始批次顺序和采样种子，重新生成至 ${input.origin.depth} 个 token。原批次有 ${input.origin.exact} / ${input.origin.checked.length} 个快照的所有 hidden、token 与掩码逐项相同。</div>`:""}</section>`;
}
function method(){
 const m=T.deployment,a=T.action_check;
 html("#page",`<section class="panel">${lead("01 / MOTIVATION","前缀代表已经完成计算的推理 token")}
 <p class="text">大型视觉语言模型思考时，机器人与场景仍在变化。等整段推理完成后才给动作策略信息，可能错过纠偏时机。我们检验动作专家能否利用较早的推理信号，同时依靠当前相机做判断。只有当前 token 的完整前向计算结束后，最后一层的向量才可读取。</p>
 <div class="flow">
 <div class="s2"><span>01 &nbsp; · &nbsp; SYSTEM 2 &nbsp; / &nbsp; 冻结</span><h3>PEAR 27B</h3><p>锚点图像、指令和可观测状态 → P0 xhigh 自回归推理。每 16 个 token 发布，结束时再发布。</p><div class="tokens"><i></i><i></i><i></i><i></i><i></i><i></i><i></i><i></i></div><small>最近 32 个向量 × 5,120 维 · BF16</small></div>
 <div class="bridge"><span>02 &nbsp; · &nbsp; 唯一训练的模块</span><h3>前缀适配器</h3><p>LayerNorm 与线性投影得到 512 维。4 个可学习查询聚合有效 token，再加入快照年龄。</p><div class="projection">512 <i>→</i> 1,024</div><small>3,160,576 个可训练参数</small></div>
 <div class="s1"><span>03 &nbsp; · &nbsp; SYSTEM 1 &nbsp; / &nbsp; 冻结主体</span><h3>π0.5 动作专家</h3><p>当前三路图像、关节和指令进入 π0.5。适配器输出加到动作专家的时间条件，逐层通过 AdaRMS 生效。</p><div class="projection">50 <i>×</i> 14</div><small>10 次流积分 · X5 双臂关节目标</small></div></div>
 <div class="grid2"><div><h3>动作从哪里来</h3><p>System 1 是在 RoboDojo 上训练至 60k 的 π0.5 策略。迁移时只训练前缀适配器。示范的 14 维动作监督整个动作块的流匹配误差。PEAR 的数值动作没有进入监督、历史或仿真执行。</p></div><div><h3>两个系统如何并行</h3><p>独立推理进程一轮只看一个锚点，轮次结束后取最新观测。动作服务每 50 步读取一次最新合法快照，允许带年龄继续使用上一轮快照。无可用条件时增强项为零。回合重置后丢弃旧版本与动作队列。</p></div></div>
 <div class="info">X5 左右两侧各 6 维关节和 1 维夹爪。输出为绝对目标，策略内部按关节差分和夹爪绝对量归一化。PEAR 提示中用可观测的上一条夹爪目标近似指尖间距，接触物体时可能有误差。三个方法都没有额外的长历史输入。</div></section>
 <section class="panel">${lead("02 / DESIGN","每个对照回答什么问题")}
 <div class="protocol-list">${Object.entries({A:["原生 π0.5","原动作策略在相同任务上的直接表现。"],B:["仅 prefill","只读输入表示，单独训练后才能验证生成推理本身的增益。本轮未训练。"],C:["完整推理","训练与部署只读结束表征。本轮未训练。"],D:["异步前缀","训练时按实测时间匹配可用前缀，在线推理过程中连续发布。"],E:["仅结束发布","复用 D 的相同权重、推理实现和观察规则，只改变发布时机。"]}).map(([k,[t,u]])=>`<div>${badge(k)}<b>${t}</b><p>${u}</p><small>${r.coverage[k]?N(r.coverage[k].episodes)+" 局已核验":"无闭环记录"}</small></div>`).join("")}</div>
 <p class="fine">A、D、E 的成功率按 PEAR 暴露分别统计。上面的局数仅说明进度。通用 Qwen 和纯推理提示 P1 尚未验证，无法由 D 对 A 的结果直接判断机器人后训练是否必要。</p></section>
 <section class="panel">${lead("03 / TRAINING","适配器训练与选权重")}
 <dl class="stats">${fact("训练示范",N(cache.split.train.demos)+" 条",N(cache.split.train.samples)+" 个窗口")+fact("轨迹留出",N(cache.split.val.demos)+" 条",N(cache.split.val.samples)+" 个窗口")+fact("实际优化步数",N(T.latest?.step),"计划 30,000 步 · 种子 0")+fact("部署 EMA",m?N(m.step)+" 步":"未锁定",m?"D / E 共用":"每 1,000 步验证")}</dl>
 <p class="text">适配器使用公开的 35 个示范任务条目，每个留出一条轨迹。先用冻结 PEAR 在示范锚点生成前缀，训练时用实测并发轨迹的控制步和发布时间联合选择。对每个示范窗口只允许使用更早观测产生的可用条件，训练还随机丢弃 20% 的条件。四卡各做 8 次梯度累积，每卡微批 8，全局批量 256，EMA 衰减 0.999。</p>
 <h3>条件速度误差相对空条件的变化</h3>${curve()}
 <p class="fine">固定噪声、流时间和 14 维目标，在有可用条件的留出配对上比较 50 步速度均方误差。选择训练前预定的候选步中误差最低的一项，排除第 0 步。不用仿真成绩挑选。${m?"选中权重的 SHA-256 为 "+m.sha256+"。":""}</p>
 ${a?`<div class="info">同噪声的 10 个环境通道中，空条件相对原策略有 ${a.fallback_vs_A.changed_lanes} 个动作块变化。接入前缀后有 ${a.D_vs_fallback.changed_lanes} 个变化，跨通道轮换内容后有 ${a.D_vs_rotated_content.changed_lanes} 个变化。这项检查只验证条件进入策略。</div>`:""}
 <h3>替换前缀后的离线误差</h3>${probes()}</section>${alignment()}`);
 point(m?.step??T.history.at(-1)?.step);
}
function records(){
 const launch=Object.entries(r.coverage).map(([m,v])=>`<tr><td>${badge(m)} ${scenario[m][0]}</td><td>${v.groups}</td><td>${v.tasks}</td><td>${N(v.episodes)}</td><td>${N(v.cameras)}</td><td>${v.removed.length}</td></tr>`).join("");
 const swaps=Object.entries(r.coverage).map(([m,v])=>v.removed.length?`<h3>${m} · 变化 ${v.removed.length} 个布局</h3><div class="grid2">${["removed","added"].map(type=>`<div><p>${type==="removed"?"初始列表中未计入":"实际新增"}</p>${v[type].map(u=>`<code>${u.task} · ${u.seed}/${u.layout_id} · ${labels[u.pear_group][0]}</code>`).join("")}</div>`).join("")}</div>`:"").join("");
 const grouped=files.filter(f=>!groups.some(g=>f.includes(g)));
 return `<section class="panel">${lead("01 / DATA PROVENANCE","PEAR 接触过哪些场景？")}
 <p class="text">采用固定版本第三阶段配置 pickup_align_all.json 中 ${protocol.stage3_unique_config_rows} 条公开布局记录。只有 general_pickup 和 align_blocks 两项任务列在其中。按机器人 arx_x5、任务、布局集和实际布局 ID 逐条核对。本地还为 ${N(protocol.indexed_layout_files)} 个候选布局文件建立了 SHA-256 索引，用于确认本次对照的文件相同。</p>
 <div class="scroll"><table><thead><tr><th>分层</th><th>初始计划</th>${modes.map(m=>`<th>${m} 实际局数</th>`).join("")}</tr></thead><tbody>
 ${groups.map(g=>`<tr><td>${labels[g][0]}</td><td>${N(r.strata[g].scheduled)}</td>${modes.map(m=>`<td>${N(r.strata[g].methods[m].n)}</td>`).join("")}</tr>`).join("")}</tbody></table></div>
 <p class="fine">初始计划中，general_pickup 的布局集 0 编号 29 和布局集 1 编号 5 不在训练清单内。评测器可能跳过不稳定布局并补入候选布局，最终分层以实际记录为准。清单不能证明 PEAR 曾训练某张具体渲染图，也不能证明清单外任务在其他预训练阶段从未出现。</p>
 <div class="info">评测任务中的“清单外”仅描述 PEAR 第三阶段。适配器使用的 35 个公开示范条目与 34 个基准任务族对应，另一个是拼写 RoboDojo。12 个随机化变体按同族处理。Open 维度没有对应的示范任务，其中 2 个任务在 PEAR 清单内。</div>
 <h3>评测覆盖与替换记录</h3>
 <div class="scroll"><table><thead><tr><th>方法</th><th>组数</th><th>任务族</th><th>局数</th><th>视频流</th><th>布局替换</th></tr></thead><tbody>${launch}</tbody></table></div>
 ${swaps||'<p>已核验样本未发现布局替换。</p>'}</section>
 <section class="panel">${lead("02 / PROTOCOL","协议和适用范围")}
 <div class="grid2">
 <div><h3>标准仿真设置</h3><p>Isaac Sim 5.1，ARX X5，三路 640 × 480 录像，常规最多 10 个并行环境，随机化按原生上限 5 个。各任务沿用原始步数上限、分数与终止条件。不同于部署在实体机器人上的实时控制，仿真随计算推进。</p></div>
 <div><h3>42 个任务如何构成</h3><p>30 个任务各 50 局，12 个任务分常规和随机场景各 25 局。每个布局种子有 54 组、2,100 局。D 的完整计划覆盖布局种子 0、1、2。A 和 E 只按实际完成的共同布局与 D 比较。</p></div>
 <div><h3>统计和检查</h3><p>每组核对原生评测结果、布局、动作和快照时序以及三路视频帧数。未完成或校验失败的分组没有进入成功率分母。CSV 中的逐局 score 使用 0 至 1，配对表和界面转成 0 至 100。整局成功以独立的 success 字段为准。</p></div>
 <div><h3>差异与局限</h3><p>配对成功率差是仅 D 成功局数减去仅对照成功局数，再除以配对数。配对达到 5 个任务族时，按任务族有放回抽样 10,000 次，显示描述性百分位区间。只有一个训练种子，区间未包含重新训练的波动。</p></div>
 </div><h3>固定权重与代码版本</h3>
 ${kv("System 2",model.pear.pear_repo)}<code>${model.pear.pear_revision}</code>
 ${kv("System 1",model.pi05.selected_repo)}<code>${model.pi05.revision}</code>
 ${kv("PEAR 清单与代码",protocol.recipe_revision)}
 <p class="fine">PEAR 采用 P0 xhigh，temperature 1.0，top-p 0.95，推理上限 256,000 token。离线缓存保留未结束状态，暂停不计作自然结束。D 与 E 使用同一套调度逻辑。闭环动作可能改变下一次观测，实际并发和耗时需据记录判断。</p></section>
 <section class="panel">${lead("03 / DOWNLOADS","数据与复核文件")}
 <p>ZIP 内所有文件都可离线打开。逐局记录按 PEAR 暴露分开，包含布局哈希、回合结果、实际步数、动作条件使用量与物理诊断标记。</p>
 ${groups.map(g=>`<h3>${labels[g][0]}</h3><div class="links">${files.filter(f=>f.includes(g)).map(name=>link(name,name.replace(g,"").replace(/^_|_\.csv/g,t=>t==="_"?"":".csv"))).join("")||"暂无文件"}</div>`).join("")}
 <h3>模型、训练与协议</h3><div class="links">${grouped.map(f=>link(f)).join("")}</div>
 <h3>独立复核</h3><p>在完整解压的目录中运行 <code>python verify_report.py</code>使用 Python 3.11 及以上的标准库即可复算训练暴露、成功率、阶段分、配对差异与录像标签，并检查每个文件的 SHA-256。<a href="SHA256SUMS" download>查看文件清单 ↓</a></p><p class="fine">首个动作块散列按批记录。轨迹与视频索引见 raw/video_manifest.json。字体采用 Noto Sans SC 字符子集，授权见 <a href="OFL.txt">OFL.txt</a>。</p></section>`;
}
function render(){
 state.tab=location.hash.slice(1);
 if(!["results","replay","method","records"].includes(state.tab))state.tab="results";
 intro();
 if(state.tab==="results")renderResults();
 if(state.tab==="replay")replay();
 if(state.tab==="method")method();
 if(state.tab==="records")html("#page",records());
}
document.addEventListener("click",e=>{
 const preview=e.target.closest("[data-preview]");
 if(preview)state.clip=+preview.dataset.preview;
 const b=e.target.closest("[data-act]");
 if(!b)return;
 const {act,value}=b.dataset;
 if(act==="scope"){
  if(state.g===value)return;
  Object.assign(state,{g:value,seed:"any",filter:"",dim:"all",sensitivity:false,clip:-1});
  render();
 }else if(act==="sensitive"){
  state.sensitivity=value==="1";renderResults();
 }else if(act==="jump"){
  $("#movie").currentTime=Number(value)/25;
 }else if(["camera","clip","case"].includes(act)){
  const v=$("#movie"),t=act==="case"?0:v.currentTime;
  if(act==="camera")state.cam=value;else state.clip=+value;
  replay(t,!v.paused,v.playbackRate);
  if(act==="case")$("#page").scrollIntoView({block:"start"});
 }
});
document.addEventListener("change",e=>{
 const k=e.target.dataset.select;if(k){state[k]=e.target.value;taskTable();}
});
document.addEventListener("input",e=>{
 if(e.target.id==="query"){state.filter=e.target.value;taskTable();}
});
for(const name of ["pointerover","focusin"])document.addEventListener(name,e=>{if(e.target.dataset.check)point(e.target.dataset.check);});
window.addEventListener("hashchange",()=>{render();window.scrollTo(0,0);});
render();
})();
