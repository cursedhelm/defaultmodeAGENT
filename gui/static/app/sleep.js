import {api,el,button,field,panel,toolbar,heading,select,input,check,notice,observe,query,progressBar} from './ui.js';
import {lineChart} from './linechart.js';

const ACTIVE=['queued','waiting','running'];
const STAGE_LABEL={gate:'Waiting for agents to stop',acquire:'Downloading base model',build:'Building pairs',train:'Training',
  export:'Merging and quantizing',baseline:'Quantizing the untrained base',eval:'Evaluating',promote:'Promoting'};
const PHASE_LABEL={loading:'Loading model',preparing:'Scoring pairs with the frozen reference',training:'Training',saving:'Saving adapter'};
const SCORE_ROWS=[['redundancy','Redundancy','lower'],['shadow_overlap','Similarity to frayed','lower'],
  ['orphan','Orphaned','lower'],['distinct2','Word variety','higher'],['empty','Empty','lower']];
const SETTING_LABEL={method:'Method',dpo_learning_rate:'DPO learning rate',sft_learning_rate:'SFT learning rate',dpo_beta:'DPO beta',bake_learning_rate:'Bake learning rate',
  epochs:'Epochs',max_steps:'Max steps (0 = all)',gradient_accumulation_steps:'Gradient accumulation',lora_r:'LoRA rank',
  lora_alpha:'LoRA alpha',max_seq_length:'Max tokens',max_prompt_chars:'Max prompt chars',max_reflection_chars:'Max reflection chars',
  rerender_prompts:'Re-render prompts with current YAML',thinned_only:'Thinned evictions only',quantization:'Quantization',
  eval_prompts:'Eval prompts',eval_max_tokens:'Eval max tokens',promote_margin:'Promote margin',auto_promote:'Promote when eval passes',
  noise_ratio:'Noise pairs per real pair (0 = off)',noise_vocabulary:'Noise vocabulary',backend:'Trainer backend',
  eval_every_steps:'Held-out every N steps',torch_compile:'torch.compile (Unsloth backend)'};

const duration=seconds=>{seconds=Math.max(0,Math.round(seconds));const h=Math.floor(seconds/3600),m=Math.floor(seconds%3600/60),s=seconds%60;
  return h?`${h}h ${m}m`:m?`${m}m ${s}s`:`${s}s`;};
const fmt=(digits=3)=>v=>Number(v).toFixed(digits);


export async function mount(root,ctx){
  const base=`/api/agents/${encodeURIComponent(ctx.agent)}/sleep`;
  root.append(heading('Sleep',ctx.agent));
  let status=null,selected=null,loading=false,settings=null;

  // -- run control ------------------------------------------------------------
  const gateBox=el('div',{class:'small'}),activeBox=el('p',{class:'small'});
  const start=button('Start run',async()=>{const run=await api(base+'/start',{method:'POST',body:{}});notice(`Started ${run.id}`);selected=run.id;await refresh();},'primary');
  const cancel=button('Cancel run',async()=>{await api(base+'/cancel',{method:'POST'});notice('Run cancelled');await refresh();},'danger');
  root.append(panel('Run',gateBox,activeBox,toolbar(start,cancel,button('Check gate',()=>refresh(true)))));

  // -- selected run: progress, curves, scorecard ---------------------------------
  const runTitle=el('h2',{},'Training'),progressBox=el('div'),charts=el('div',{class:'charts'}),metricsNote=el('p',{class:'small muted'});
  root.append(el('section',{class:'panel'},el('div',{class:'panel-title'},runTitle),el('div',{class:'panel-body'},progressBox,charts,metricsNote)));
  const evalTitle=el('h2',{},'Eval'),evalBox=el('div');
  root.append(el('section',{class:'panel'},el('div',{class:'panel-title'},evalTitle),el('div',{class:'panel-body'},evalBox)));

  // -- run settings --------------------------------------------------------------
  const settingsGrid=el('div',{class:'settings-grid'}),settingsState=el('span',{class:'small muted'}),controls={};
  root.append(panel('Run settings',settingsGrid,toolbar(button('Save settings',saveSettings,'primary'),button('Defaults',()=>{
    for(const [name,spec] of Object.entries(settings))setControl(name,spec.default);settingsState.textContent='defaults loaded · save to apply';}),settingsState)));

  // -- history, base model, DMN model, schedule, log ------------------------------
  const runsBox=el('div');root.append(panel('Runs',runsBox));
  const baseLine=el('p',{class:'small'});
  const q=input('',{placeholder:'Search Hugging Face, e.g. gemma-4 or Qwen3.5'}),author=input('unsloth',{placeholder:'Owner (optional)'});
  const results=el('div');
  const download=button('Download',async()=>{const state=await api(base+'/download',{method:'POST'});notice(`Downloading ${state.repo}`);await refresh();});
  root.append(panel('Base model',baseLine,el('div',{class:'two'},field('Search',q),field('Owner',author)),toolbar(button('Search',search,'primary'),download),results));
  const modelsBox=el('div',{class:'small'});
  const time=input('',{placeholder:'HH:MM, empty for manual only'}),scheduleLine=el('span',{class:'small muted'});
  root.append(el('div',{class:'two'},
    panel('DMN model',modelsBox,toolbar(button('Roll back',async()=>{const s=await api(base+'/rollback',{method:'POST'});notice(`DMN model: ${s.current.name} · applies on next launch`);await refresh();}))),
    panel('Nightly schedule',field('Start time',time),toolbar(
      button('Save',async()=>{await api(base+'/schedule',{method:'PUT',body:{time:time.value.trim()||null}});notice('Schedule saved');await refresh();}),
      button('Manual only',async()=>{await api(base+'/schedule',{method:'PUT',body:{time:null}});time.value='';notice('Manual runs only');await refresh();}),scheduleLine))));
  const logTitle=el('summary',{},'Run log'),log=el('pre',{class:'process-output'});
  root.append(el('details',{},logTitle,log));

  // -- settings form ------------------------------------------------------------
  function setControl(name,value){const c=controls[name];if(!c)return;if(c.type==='checkbox')c.checked=!!value;else c.value=value??'';}
  function buildSettings(){
    settingsGrid.replaceChildren();
    for(const [name,spec] of Object.entries(settings)){
      let control;
      if(spec.type==='bool'){control=el('input',{type:'checkbox',checked:!!spec.value});settingsGrid.append(el('label',{class:'field inline',title:spec.description},control,el('span',{},SETTING_LABEL[name]??name)));}
      else{control=spec.type.startsWith('choice:')?select(spec.type.slice(7).split(','),String(spec.value)):input(String(spec.value??''),{inputmode:spec.type==='str'?undefined:'decimal'});
        settingsGrid.append(field(SETTING_LABEL[name]??name,control,spec.description+(spec.value!==spec.default?` (default ${spec.default})`:'')));}
      controls[name]=control;
    }
  }
  async function saveSettings(){
    const values={};
    for(const [name,spec] of Object.entries(settings)){
      const c=controls[name];let value=spec.type==='bool'?c.checked:c.value.trim();
      if(spec.type==='int')value=parseInt(value,10);else if(spec.type==='float')value=parseFloat(value);
      if(typeof value==='number'&&Number.isNaN(value))throw new Error(`${SETTING_LABEL[name]??name} must be a number`);
      if(value!==spec.value)values[name]=value;
    }
    if(!Object.keys(values).length){settingsState.textContent='no changes';return;}
    settings=await api(base+'/settings',{method:'PUT',body:{values}});buildSettings();
    settingsState.textContent=`saved ${Object.keys(values).length} setting(s) · used by the next run`;notice('Run settings saved');
  }

  // -- rendering ------------------------------------------------------------------
  function renderProgress(detail){
    const run=detail.run,progress=detail.progress;
    if(!ACTIVE.includes(run.status)){
      const end=run.finished?` · finished ${run.finished.replace('T',' ')}`:'';
      progressBox.replaceChildren(el('p',{class:'small'},`${run.status}${run.promoted?' · promoted':''}${end}${run.error?` · ${run.error}`:''}`));return;
    }
    if(run.stage==='train'&&progress&&progress.phase){
      if(progress.phase==='training'&&progress.max_steps){
        const elapsed=(progress.updated-progress.started),rate=progress.step?elapsed/progress.step:0;
        const eta=rate?` · about ${duration(rate*(progress.max_steps-progress.step))} left`:'';
        progressBox.replaceChildren(progressBar(progress.step/progress.max_steps,
          `Training · step ${progress.step} of ${progress.max_steps} · epoch ${Number(progress.epoch).toFixed(2)} of ${progress.epochs}`,`${duration(elapsed)} elapsed${eta}`));
      }else progressBox.replaceChildren(progressBar(0,PHASE_LABEL[progress.phase]??progress.phase,progress.rows?`${progress.rows} pairs`:''));
      return;
    }
    if(run.stage==='eval'&&progress&&progress.stage==='eval'){
      const parts=progress.models.length,fraction=(progress.model_index+progress.done/Math.max(1,progress.total))/parts;
      progressBox.replaceChildren(progressBar(fraction,`Evaluating ${progress.model} · prompt ${progress.done} of ${progress.total}`,`model ${progress.model_index+1} of ${parts}`));return;
    }
    progressBox.replaceChildren(progressBar(0,STAGE_LABEL[run.stage]??run.stage??run.status,''));
  }
  function renderCharts(detail){
    const m=detail.metrics||[],series=key=>m.filter(e=>e[key]!==undefined).map(e=>[e.step,e[key]]);
    const dpo=(detail.run.method??'dpo')==='dpo';
    const blocks=[lineChart({title:'Loss',note:dpo?'DPO starts near 0.693 (no preference)':'',series:[{name:'loss',points:series('loss')}],reference:dpo?Math.LN2:undefined})];
    if(dpo){
      blocks.push(lineChart({title:'Picks the survivor',note:'share of pairs where the surviving reflection is preferred; 0.5 is chance',
        series:[{name:'accuracy',points:series('rewards/accuracies')}],domain:[0,1],reference:0.5,format:fmt(2)}));
      blocks.push(lineChart({title:'Reward margin',note:'surviving minus frayed; above 0 means the survivor is preferred',
        series:[{name:'margin',points:series('rewards/margins')}],reference:0}));
      blocks.push(lineChart({title:'Rewards',note:'implicit reward of each side against the frozen base',
        series:[{name:'surviving',points:series('rewards/chosen')},{name:'frayed',points:series('rewards/rejected')}],reference:0}));
      if(m.some(e=>e['source/noise/rewards/accuracies']!==undefined))
        blocks.push(lineChart({title:'Picks the survivor, by pair source',note:'real frayed pairs vs vocabulary-noise pairs',
          series:[{name:'real',points:series('source/real/rewards/accuracies')},{name:'noise',points:series('source/noise/rewards/accuracies')}],
          domain:[0,1],reference:0.5,format:fmt(2)}));
    }
    const held=detail.held_out||[],heldSeries=key=>held.filter(e=>e[key]!==undefined).map(e=>[e.step,e[key]]);
    if(held.length){
      blocks.push(lineChart({title:'Held-out loss',note:'unseen real pairs; below 0.693 means the preference generalises',
        series:[{name:'held-out loss',points:heldSeries('eval_loss')}],reference:Math.LN2}));
      if(dpo)blocks.push(lineChart({title:'Held-out picks the survivor',note:'unseen real pairs; 0.5 is chance',
        series:[{name:'held-out accuracy',points:heldSeries('eval_rewards/accuracies')}],domain:[0,1],reference:0.5,format:fmt(2)}));
    }
    charts.replaceChildren(...blocks);
    const last=m[m.length-1];
    metricsNote.textContent=m.length?`${m.length} steps logged${last.peak_vram_gb?` · peak VRAM ${last.peak_vram_gb} GB`:''}${last.learning_rate!==undefined?` · learning rate ${Number(last.learning_rate).toExponential(1)}`:''}`
      :'Curves appear as soon as the first training step is logged.';
  }
  function renderEval(detail){
    const e=detail.run.eval||{},scores=e.scores||{},models=['baseline','candidate','current'].filter(k=>scores[k]);
    if(!models.length){evalBox.replaceChildren(el('p',{class:'muted small'},detail.run.stage==='eval'?'Scores appear as each model finishes.':'No eval yet for this run.'));return;}
    const names={baseline:'Untrained base',candidate:'This run',current:'Current DMN model'};
    const better=(key,dir)=>{const base=scores.baseline?.[key],cand=scores.candidate?.[key];if(base===undefined||cand===undefined)return false;return dir==='lower'?cand<base:cand>base;};
    const table=el('table',{class:'table'},
      el('thead',{},el('tr',{},el('th',{},'Metric'),models.map(k=>el('th',{},names[k])),el('th',{},'Change vs base'))),
      el('tbody',{},SCORE_ROWS.map(([key,label,dir])=>el('tr',{},el('td',{},label,el('span',{class:'small muted'},` (${dir} is better)`)),
        models.map(k=>el('td',{class:k==='candidate'&&better(key,dir)?'score-better':undefined},scores[k][key]!==undefined?Number(scores[k][key]).toFixed(3):'—')),
        el('td',{},scores.candidate&&scores.baseline?`${scores.candidate[key]-scores.baseline[key]>=0?'+':''}${(scores.candidate[key]-scores.baseline[key]).toFixed(3)}`:'—')))));
    const verdict=e.passed===undefined?null:el('p',{},e.passed?'✓ Passed: ':'✗ Not promoted: ',e.passed?'frays less than the base without degenerating.':(e.reasons||[]).join('; '));
    evalBox.replaceChildren(el('p',{class:'small muted'},`${e.prompts??'?'} held-out DMN prompts, scored against the agent's own indexes`),table,verdict);
  }
  function renderStatus(){
    const s=status;
    if(s.gate){gateBox.replaceChildren(s.gate.open?el('p',{},`Gate open${s.gate.free_vram_gb!=null?` · ${s.gate.free_vram_gb} GB VRAM free`:''}`):
      el('div',{},el('p',{},'Gate closed: training waits until these stop'),el('ul',{},s.gate.blockers.map(b=>el('li',{},b)))),
      ...s.gate.notes.map(n=>el('p',{class:'muted'},n)));}
    else if(!gateBox.childNodes.length)gateBox.replaceChildren(el('p',{class:'muted'},'Check gate to see whether agents are running.'));
    const active=s.active;
    activeBox.textContent=active?`Active run ${active.id??active.run_id} · ${active.status}`:`No run active · base ${s.base_model??'not selected'} · ${s.method}`;
    start.disabled=!!active||!s.base_model;cancel.disabled=!active;
    baseLine.replaceChildren(s.base_model?`Training from ${s.base_model} · ${s.base_cached?'cached':'not downloaded yet'}`:'No base model selected. Search and select a full-weight model.',
      s.download?` · download ${s.download.repo}: ${s.download.status}`:'',` · writes ${s.quantization} GGUFs to ${s.models_dir}`);
    download.disabled=!s.base_model||s.base_cached||s.download?.status==='running';
    const current=s.models.current;
    modelsBox.replaceChildren(el('p',{},current?`${current.name} via ${current.provider??s.serve_provider} (applies on next launch)`:'No promoted model; the DMN uses its configured route.'),
      ...(s.models.previous||[]).slice(0,3).map(m=>el('p',{class:'muted'},`previous: ${m.name}`)));
    if(document.activeElement!==time)time.value=s.schedule.time??'';
    scheduleLine.textContent=s.schedule.scheduled?`next ${s.schedule.next_run??'?'}`:(s.schedule.note??'manual only');
    if(!s.runs.length){runsBox.replaceChildren(el('p',{class:'empty'},'No sleep runs yet.'));return;}
    runsBox.replaceChildren(el('table',{class:'table'},
      el('thead',{},el('tr',{},['Run','Status','Method','Stage','Redundancy vs base','Model',''].map(h=>el('th',{},h)))),
      el('tbody',{},s.runs.map(run=>{
        const sc=run.eval?.scores||{},delta=sc.candidate&&sc.baseline?(sc.candidate.redundancy-sc.baseline.redundancy):null;
        return el('tr',{class:run.id===selected?'selected':undefined},
          el('td',{},run.id),el('td',{},run.status+(run.promoted?' · promoted':'')),el('td',{},run.method),el('td',{},run.stage??'—'),
          el('td',{},delta===null?'—':`${delta>=0?'+':''}${delta.toFixed(3)}${run.eval?.passed===false?' · not promoted':run.eval?.passed?' · passed':''}`),
          el('td',{},run.model?.name??'—'),
          el('td',{},button('View',async()=>{selected=run.id;renderStatus();await showRun();}),
            run.model&&!run.promoted&&current?.name!==run.model.name?button('Promote',async()=>{await api(base+'/promote',{method:'POST',body:{run_id:run.id}});notice(`DMN model: ${run.model.name}`);await refresh();}):null));}))));
  }
  async function showRun(){
    if(!selected){runTitle.textContent='Training';progressBox.replaceChildren(el('p',{class:'muted small'},'Start a run to see its progress and curves.'));
      charts.replaceChildren();metricsNote.textContent='';evalBox.replaceChildren();log.textContent='';return;}
    const detail=await api(`${base}/runs/${encodeURIComponent(selected)}?`+query({lines:300}));
    runTitle.textContent=`Training · ${selected} · ${detail.run.method}`;evalTitle.textContent=`Eval · ${selected}`;
    renderProgress(detail);renderCharts(detail);renderEval(detail);
    logTitle.textContent=`Run log · ${selected}`;log.textContent=detail.log.join('\n')||'No output yet.';
    if(detail.run.error)log.textContent+=`\n\n${detail.run.error}`;
  }
  async function search(){
    if(!q.value.trim())throw new Error('Enter a search term');
    results.replaceChildren(el('p',{class:'small muted'},'searching…'));
    const data=await api('/api/hf/search?'+query({q:q.value.trim(),author:author.value.trim()}));
    if(!data.results.length){results.replaceChildren(el('p',{class:'empty'},'No full-weight text models matched.'));return;}
    results.replaceChildren(el('table',{class:'table'},
      el('thead',{},el('tr',{},['Repository','Size','Task','Train VRAM','Downloads',''].map(s=>el('th',{},s)))),
      el('tbody',{},data.results.map(r=>el('tr',{},
        el('td',{},r.id,r.gated?' · gated':'',r.cached?' · cached':''),el('td',{},`${r.params_b}B`),el('td',{},r.task),
        el('td',{},`~${r.train_vram_gb} GB`),el('td',{},String(r.downloads)),
        el('td',{},button('Select',async()=>{await api(base+'/select',{method:'POST',body:{repo:r.id}});notice(`Base model: ${r.id}`);await refresh();})))))));
  }
  async function refresh(gate=false){
    if(loading||!ctx.current())return;loading=true;
    try{
      status=await api(base+'?'+query({gate:gate?'true':''}));if(!ctx.current())return;
      const activeId=status.active?.id??status.active?.run_id;
      if(activeId)selected=activeId;else if(!selected&&status.runs.length)selected=status.runs[0].id;
      renderStatus();await showRun();
    }finally{loading=false;}
  }

  settings=await api(base+'/settings');buildSettings();
  await refresh(true);
  // The server emits a status heartbeat every few seconds; follow active runs with it.
  return observe(ctx,event=>{const topic=event.detail.topic;
    if(topic==='sleep'||(topic==='status'&&(status?.active||status?.download?.status==='running'||ACTIVE.includes(status?.runs?.[0]?.status))))
      refresh().catch(e=>notice(e.message,true));});
}
