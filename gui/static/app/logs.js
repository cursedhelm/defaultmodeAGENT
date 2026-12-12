import {api,el,button,toolbar,heading,select,input,notice,pretty,query} from './ui.js';
import {runningAgents} from './running.js';

export async function mount(root,ctx){
  const base=`/api/agents/${encodeURIComponent(ctx.agent)}/logs`;let rows=[],follow=true,busy=false;
  const source=select([{id:'all',label:'All events'},{id:'bot',label:'Runtime'},{id:'api',label:'API calls'}],'all',()=>load(true));
  const search=input('',{type:'search',placeholder:'Search event metadata','aria-label':'Search logs'});
  const refresh=select([{id:'0',label:'Off'},{id:'5',label:'5s'},{id:'10',label:'10s'},{id:'30',label:'30s'}],'5');
  const list=el('div',{class:'panel row-list'}),detail=el('pre',{class:'code-detail'},'Select an event.');
  const info=el('span',{class:'small muted'}),number=input('',{type:'number',min:1,placeholder:'Event number','aria-label':'Event number'});
  root.append(heading('Logs',ctx.agent),toolbar(source,search,refresh,button('Refresh',()=>load(true)),button('Older',async()=>{
    if(!rows.length)return;follow=false;const data=await api(base+'?'+query({source:source.value,search:search.value,before:Math.min(...rows.map(r=>r.id))}));rows=data.records;render();
  }),el('a',{href:base+'/export?source=all',download:''},'Export')),info);
  const inspector=el('div',{class:'panel'},el('div',{class:'panel-title'},el('h2',{},'Event'),toolbar(number,button('Open',()=>inspect(Number(number.value))))),detail);
  // Events for this agent (two thirds) beside every running agent (one third), as in the TUI.
  const running=runningAgents(ctx);
  root.append(el('div',{class:'logs-layout'},el('div',{class:'split'},list,inspector),running.node));
  async function inspect(value){if(!value)return;const data=await api(base+'?'+query({event:value}));detail.textContent=data.records.length?pretty(data.records[0]):'Event not found.';}
  function render(){
    info.textContent=`${rows.length} events · ${follow?'following':'follow paused'}`;
    list.replaceChildren(...rows.map(row=>el('div',{class:'item-row',tabIndex:0,onclick:()=>inspect(row.id),onkeydown:event=>{if(event.key==='Enter')inspect(row.id);}},
      el('div',{class:'row-meta'},el('span',{},'#'+row.id),el('span',{},row.timestamp??row.created_at??row.occurred_at_utc??'')),
      el('div',{},row.event??row.event_type??row.component??'event'),
      el('div',{class:'small muted'},[row.flow,row.model,row.status,row.phase].filter(Boolean).join(' / ')))));
    if(!rows.length)list.append(el('div',{class:'empty'},'No matching events.'));
  }
  async function load(full=false){
    if(busy||!ctx.current())return;busy=true;
    try{const data=await api(base+'?'+query({source:source.value,search:search.value,after:full?null:Math.max(0,...rows.map(r=>r.id))}));
      if(!ctx.current())return;
      if(full){rows=data.records;follow=true;}else if(data.records.length)rows=[...data.records,...rows].filter((r,i,a)=>a.findIndex(v=>v.id===r.id)===i).sort((a,b)=>b.id-a.id).slice(0,ctx.boot.page_size);
      render();
    }catch(error){notice(error.message,true);}finally{busy=false;}
  }
  let debounce;search.addEventListener('input',()=>{clearTimeout(debounce);debounce=setTimeout(()=>load(true),300);});
  let tick=0;const timer=setInterval(()=>{tick++;if(follow&&Number(refresh.value)&&tick%Number(refresh.value)===0)load();},1000);
  await Promise.all([load(true),running.refresh()]);return()=>{clearInterval(timer);clearTimeout(debounce);running.dispose();};
}
