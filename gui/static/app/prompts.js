import {api,el,button,toolbar,heading,input,notice,pretty} from './ui.js';
const drafts=new Map();

export async function mount(root,ctx){
  const base=`/api/agents/${encodeURIComponent(ctx.agent)}/prompts`;let data=await api(base);
  const draft=drafts.get(ctx.agent);if(draft)data.revision=draft.revision;const system=el('textarea',{class:'code-editor',spellcheck:false,'aria-label':'System prompts'},draft?.system??data.system);
  const formats=el('textarea',{class:'code-editor',spellcheck:false,'aria-label':'Prompt formats'},draft?.formats??data.formats);
  const dirty=el('span',{class:'small muted'}),validation=el('div',{class:'error-list'}),name=input('',{placeholder:'New profile name','aria-label':'New profile name'});
  const payload=()=>({system:system.value,formats:formats.value,revision:data.revision});
  function changed(){const isDirty=system.value!==data.system||formats.value!==data.formats;dirty.textContent=isDirty?'● unsaved':'saved';if(isDirty)drafts.set(ctx.agent,payload());else drafts.delete(ctx.agent);}
  system.oninput=formats.oninput=changed;
  function show(result){
    const lines=[];for(const category of ['system','formats'])for(const [key,value] of Object.entries(result[category]??{}))if(value.missing?.length)lines.push(`${category}.${key}: ${value.missing.join(', ')}`);
    validation.textContent=lines.join('\n')||'All required tokens present.';
  }
  root.append(heading('Prompts',dirty),toolbar(button('Save',async()=>{const result=await api(base,{method:'PUT',body:payload()});show(result.validation);if(result.saved){data=result;changed();notice(result.validation.valid?'Prompts saved · reconnect to apply':'Saved · existing token warnings remain');}else notice('Resolve new validation errors before saving',true);},'primary'),
    button('Validate',async()=>show(await api(base+'/validate',{method:'POST',body:payload()}))),button('Reload',async()=>{data=await api(base);system.value=data.system;formats.value=data.formats;drafts.delete(ctx.agent);changed();}),
    el('span',{class:'spacer'}),name,button('Create',async()=>{await api('/api/agents',{method:'POST',body:{name:name.value}});await ctx.refreshAgents(name.value);})),
    el('div',{class:'two'},el('section',{class:'panel'},el('div',{class:'panel-title'},el('h2',{},'system_prompts.yaml')),system),
      el('section',{class:'panel'},el('div',{class:'panel-title'},el('h2',{},'prompt_formats.yaml')),formats)),validation);
  changed();
}
