import {api,operation,el,button,field,panel,toolbar,heading,select,input,check,notice,observe,query,pretty,id} from './ui.js';

export async function mount(root,ctx){
  const base=`/api/agents/${encodeURIComponent(ctx.agent)}`;
  root.append(heading('Launch',ctx.agent));
  const [providers,configuration,embedding]=await Promise.all([api('/api/providers?'+query({agent:ctx.agent})),api(base+'/config'),api(base+'/embedding')]);
  const options=providers.map(p=>({id:p.id,label:p.id+(p.available?'':' · key missing')}));
  function route(title,provider='',model='',inherit=false){
    const picker=select(inherit?[{id:'',label:'Follow generation'},...options]:[{id:'',label:'Select provider'},...options],provider);
    const models=el('datalist',{id:'models-'+id()});const modelInput=input(model,{list:models.id,placeholder:inherit?'Follow generation':'Model'});
    const state=el('span',{class:'small muted'});let sequence=0;
    async function load(){
      const seq=++sequence;if(!picker.value){models.replaceChildren();return;}
      state.textContent='reading catalogue…';
      try{const data=await api(base+'/models?'+query({provider:picker.value}));if(seq!==sequence)return;
        models.replaceChildren(...data.models.map(m=>el('option',{value:m})));state.textContent=data.models.length?`${data.models.length} models`:'No models advertised · manual entry available';
        if(!modelInput.value)modelInput.value=providers.find(p=>p.id===picker.value)?.default_model??'';
      }catch(error){if(seq===sequence)state.textContent=error.message;}
    }
    picker.onchange=()=>{modelInput.value='';load();};
    const node=panel(title,field('Provider',picker),field('Model',modelInput),models,toolbar(button('Refresh',load),state));
    if(provider)load();return {node,picker,model:modelInput};
  }
  const settings=configuration.effective;
  const foreground=route('Generation');
  const dmn=route('DMN',settings.dmn.dmn_api_type??'',settings.dmn.dmn_model??'',true);
  const reader=route('READER',settings.reading.reader_api_type??'',settings.reading.reader_model??'',true);
  const chron=check('Chronpression',settings.dmn.use_chronpression);dmn.node.querySelector('.panel-body').append(chron.label);
  root.append(el('div',{class:'grid'},foreground.node,dmn.node,reader.node));
  const request=()=>({provider:foreground.picker.value,model:foreground.model.value||null,
    dmn_provider:dmn.picker.value||null,dmn_model:dmn.model.value||null,
    reader_provider:reader.picker.value||null,reader_model:reader.model.value||null,chronpression:chron.node.checked});
  const instances=el('div',{class:'panel'});const processOutput=el('pre',{class:'process-output'});
  const start=button('Start Discord',async()=>{if(!foreground.picker.value)throw new Error('Select a generation provider');await operation(await api(base+'/launch',{method:'POST',body:request()}));await refresh();},'primary');
  root.append(toolbar(start,button('Stop All',async()=>{await operation(await api('/api/stop-all',{method:'POST'}));await refresh();},'danger')));
  root.append(instances,el('details',{},el('summary',{},'Process output'),processOutput));
  let loading=false;
  async function refresh(){
    if(loading||!ctx.current())return;loading=true;
    try{const rows=await api('/api/agents');if(!ctx.current())return;
      const active=rows.filter(row=>row.runtime.state!=='offline');
      instances.replaceChildren(el('div',{class:'panel-title'},el('h2',{},'Instances'),`${active.length} running`));
      if(!active.length)instances.append(el('div',{class:'empty'},'No running instances.'));
      else instances.append(el('table',{class:'table'},el('thead',{},el('tr',{},['Agent','Host','State','Model',''].map(s=>el('th',{},s)))),el('tbody',{},active.map(row=>el('tr',{},
        el('td',{},row.name),el('td',{},row.runtime.host??'—'),el('td',{},row.runtime.state),el('td',{},row.runtime.model??'—'),
        el('td',{},row.runtime.host==='discord'?button('Stop',async()=>{await operation(await api(`/api/agents/${encodeURIComponent(row.name)}/stop`,{method:'POST'}));await refresh();}):el('a',{href:'#chat'},'Chat')))))));
      const out=await api(base+'/process-output');processOutput.textContent=out.lines.join('\n')||'No output captured in this session.';
    }finally{loading=false;}
  }
  const profile={...embedding.profile};
  const embedProvider=select(options,profile.provider),endpoint=input(profile.api_base),model=input(profile.model),repo=input(profile.hf_repo??''),executable=input(profile.executable??'');
  const catalogue=el('datalist',{id:'embed-models-'+id()});model.setAttribute('list',catalogue.id);
  embedProvider.onchange=async()=>{try{const defaults=await api(base+'/embedding/defaults?'+query({provider:embedProvider.value}));Object.assign(profile,defaults.profile);
    endpoint.value=profile.api_base;model.value=profile.model;repo.value=profile.hf_repo??'';executable.value=profile.executable??'';catalogue.replaceChildren();
  }catch(error){notice(error.message,true);}};
  const embedState=el('span',{class:'small muted'});let owned=embedding.owned;
  const readProfile=()=>({...profile,provider:embedProvider.value,api_base:endpoint.value,model:model.value,hf_repo:repo.value,executable:executable.value,enabled:true});
  async function action(name){const result=await operation(await api(base+'/embedding/'+name,{method:'POST',body:readProfile()}));
    if(result.models)catalogue.replaceChildren(...result.models.map(value=>el('option',{value})));
    embedState.textContent=result.message??(name==='models'?`${result.models.length} models`:name+' complete');
    if(name==='start')owned=true;if(name==='stop')owned=false;stopEmbed.disabled=!owned;
  }
  const stopEmbed=button('Stop',()=>action('stop'));stopEmbed.disabled=!owned;
  root.append(panel('Embedding',el('div',{class:'grid'},field('Provider',embedProvider),field('Endpoint',endpoint),field('Model',model)),catalogue,
    el('details',{},el('summary',{},'Local server'),el('div',{class:'two'},field('Hugging Face repository / quantization',repo),field('Executable',executable))),
    toolbar(button('Models',()=>action('models')),button('Check',()=>action('check')),
      button('Save',async()=>{const current=await api(base+'/config');await api(base+'/config',{method:'PATCH',body:{revision:current.revision,patch:{embedding:readProfile()}}});notice('Embedding profile saved · reconnect to apply');}),
      button('Start',()=>action('start')),stopEmbed,embedState)));
  await refresh();const off=observe(ctx,event=>{if(['status','runtime','process'].includes(event.detail.topic))refresh().catch(error=>notice(error.message,true));});
  return off;
}
