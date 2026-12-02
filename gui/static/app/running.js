import {api,operation,el,button,observe} from './ui.js';

// Every running agent as a card: state, model, its latest output line, and Stop.
// The web counterpart of the TUI's RunningAgents column (shown beside the Logs view).
export function runningAgents(ctx){
  const body=el('div',{class:'running-list'});
  const node=el('section',{class:'panel running-panel'},el('div',{class:'panel-title'},el('h2',{},'Running')),body);
  let loading=false;
  async function refresh(){
    if(loading||!ctx.current())return;loading=true;
    try{
      const rows=(await api('/api/agents')).filter(row=>row.runtime.state!=='offline');
      if(!ctx.current())return;
      const cards=await Promise.all(rows.map(async row=>{
        const discord=row.runtime.host==='discord';
        let ticker='';
        if(discord){const out=await api(`/api/agents/${encodeURIComponent(row.name)}/process-output`);ticker=out.lines.at(-1)??'';}
        const action=discord
          ?button('Stop',async()=>{await operation(await api(`/api/agents/${encodeURIComponent(row.name)}/stop`,{method:'POST'}));await refresh();})
          :el('a',{href:'#chat'},'Chat');
        return el('div',{class:'running-card'},
          el('div',{class:'row-meta'},el('strong',{},row.name),el('span',{},`● ${row.runtime.state}`)),
          el('div',{class:'small muted'},[row.runtime.host,row.runtime.provider,row.runtime.model].filter(Boolean).join(' · ')),
          el('div',{class:'ticker'},ticker),
          action);
      }));
      body.replaceChildren(...(cards.length?cards:[el('div',{class:'empty'},'none')]));
    }finally{loading=false;}
  }
  const off=observe(ctx,event=>{if(['status','runtime','process'].includes(event.detail.topic))refresh().catch(()=>{});});
  return {node,refresh,dispose:off};
}
