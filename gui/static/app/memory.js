import {api,el,button,toolbar,heading,select,input,field,check,notice,query,pretty} from './ui.js';

export async function mount(root,ctx){
  const base=`/api/agents/${encodeURIComponent(ctx.agent)}`;let data,page=1,edits=[],selected=null,version='',request=0,previewing=false;
  const search=input('',{type:'search',placeholder:'Search memory','aria-label':'Search memory'}),owner=select([{id:'',label:'All owners'}]);
  const status=el('span',{class:'small muted'}),list=el('div',{class:'panel row-list'}),inspector=el('div',{class:'panel-body'}),pager=el('span',{});
  const find=input('',{placeholder:'Find','aria-label':'Find text'}),replace=input('',{placeholder:'Replace','aria-label':'Replacement'}),caseSensitive=check('case'),whole=check('whole');
  const save=button('Commit',async()=>{if(!edits.length)return;await api(base+'/memories/commit',{method:'POST',body:{revision:version,edits}});edits=[];version='';await load();notice('Checkpoint committed');},'primary');save.disabled=true;
  const discard=button('Discard',()=>{edits=[];version='';draw();});
  async function stage(edit){if(!data.revision||data.source!=='offline checkpoint')throw new Error('This source is read-only');
    if(previewing)throw new Error('Wait for the current preview');previewing=true;
    try{
    if(version&&version!==data.revision)throw new Error('Checkpoint changed; discard or reload the draft');
    const candidate=[...edits,edit];const preview=await api(base+'/memories/preview',{method:'POST',body:{revision:data.revision,edits:candidate}});
    version=data.revision;edits=candidate;draw();notice(`${edits.length} staged · `+preview.results.map(item=>item.changes!==undefined?`${item.changes}/${item.processed} replacements`:item.removed!==undefined?`${item.removed} deletions`:`#${item.id} ${item.kind}`).join(' · '));
    }finally{previewing=false;}
  }
  root.append(heading('Memory',ctx.agent),toolbar(search,owner,button('Search',()=>{page=1;return load();}),button('Reload',load),save,discard,button('Selves',showSelves)),
    toolbar(find,replace,caseSensitive.label,whole.label,button('Stage replace',()=>{if(!find.value)throw new Error('Enter find text');return stage({kind:'replace',find:find.value,replace:replace.value,owner:owner.value||null,case_sensitive:caseSensitive.node.checked,whole_words:whole.node.checked});}),
      button('Stage owner deletion',()=>{if(!owner.value)throw new Error('Select an owner');return stage({kind:'delete_owner',owner:owner.value});},'danger')),
    status,el('div',{class:'split'},list,el('section',{class:'panel'},el('div',{class:'panel-title'},el('h2',{},'Inspector')),inspector)),
    toolbar(button('Previous',async()=>{if(page>1){page--;await load();}}),pager,button('Next',async()=>{if(page<(data?.pagination?.total_pages??1)){page++;await load();}})));
  function draw(){
    if(!data)return;
    save.disabled=!edits.length||!data.revision||data.source!=='offline checkpoint';
    status.textContent=`${data.stats.memories} memories · ${data.stats.terms} terms · ${data.source} · ${edits.length} staged`;
    pager.textContent=`${data.pagination.page??1} / ${data.pagination.total_pages??1} · ${data.pagination.total??0} results`;
    list.replaceChildren(...data.memories.map(memory=>{
      const pending=edits.filter(e=>e.memory_id===memory.id);const updated=pending.findLast(e=>e.kind==='update');const deleted=pending.some(e=>e.kind==='delete');
      return el('div',{class:'item-row',tabIndex:0,'aria-selected':String(selected===memory.id),onclick:()=>inspect(memory),onkeydown:event=>{if(event.key==='Enter')inspect(memory);}},
        el('div',{class:'row-meta'},el('span',{},`#${memory.id} · ${memory.user_id??'—'}`),el('span',{},deleted?'deleted':pending.length?'staged':Number(memory.score).toFixed(3))),
        el('div',{class:'preview'},updated?.text??memory.text));
    }));if(!data.memories.length)list.append(el('div',{class:'empty'},'No matching memories.'));
  }
  function inspect(memory){selected=memory.id;draw();const draft=edits.findLast(e=>e.kind==='update'&&e.memory_id===memory.id);
    const text=el('textarea',{rows:16,readOnly:data.source!=='offline checkpoint','aria-label':'Memory text'},draft?.text??memory.text);
    inspector.replaceChildren(el('div',{class:'node-title'},'#'+memory.id),el('span',{class:'small muted'},memory.user_id??'—'),text,
      toolbar(button('Stage update',()=>stage({kind:'update',memory_id:memory.id,text:text.value})),button('Stage deletion',()=>stage({kind:'delete',memory_id:memory.id}),'danger')));
  }
  async function load(){const seq=++request;const result=await api(base+'/memories?'+query({q:search.value,owner:owner.value,page}));if(seq!==request||!ctx.current())return;
    data=result;const current=owner.value;owner.replaceChildren(el('option',{value:''},'All owners'),...data.owners.map(value=>el('option',{value},value)));owner.value=current;
    draw();inspector.replaceChildren(el('p',{class:'muted'},'Select a memory.'));
  }
  async function showSelves(){const result=await api(base+'/selves');inspector.replaceChildren(el('h2',{},'Relational selves'),el('p',{class:'small muted'},`${result.pending.length} consolidation jobs pending`),
    ...result.documents.map(doc=>el('details',{},el('summary',{},doc.owner_key),el('p',{class:'small muted'},doc.updated_at??''),el('pre',{},doc.markdown))));
    if(!result.documents.length)inspector.append(el('p',{class:'empty'},'No documents yet.'));
  }
  search.onkeydown=event=>{if(event.key==='Enter'){page=1;load().catch(error=>notice(error.message,true));}};
  owner.onchange=()=>{page=1;load().catch(error=>notice(error.message,true));};await load();
}
