import {api,operation,el,button,field,panel,toolbar,heading,select,input,notice,query,id} from './ui.js';

// Same roles, wording and saved fields as the TUI Launch tab: Chat (launch.chat), DMN
// (dmn.*; chronpression is a model choice) and Reader (reading.*). Running agents are on Logs.
const CHRONPRESSION='chronpression';

export async function mount(root,ctx){
  const base=`/api/agents/${encodeURIComponent(ctx.agent)}`;
  root.append(heading('Launch',ctx.agent));
  const [providers,configuration,embedding]=await Promise.all([api('/api/providers?'+query({agent:ctx.agent})),api(base+'/config'),api(base+'/embedding')]);
  const options=providers.map(p=>({id:p.id,label:p.id+(p.available?'':' (off)')}));
  function route(title,provider='',model='',followsChat=false,extras=[]){
    const picker=select(followsChat?[{id:'',label:'same as chat'},...options]:[{id:'',label:'provider'},...options],provider);
    const models=el('datalist',{id:'models-'+id()});const modelInput=input(model,{list:models.id,placeholder:followsChat?'same as chat':'model id'});
    const suggest=list=>models.replaceChildren(...[...extras,...list].map(m=>el('option',{value:m})));
    const state=el('span',{class:'small muted'});let sequence=0;
    async function load(){
      const seq=++sequence;suggest([]);if(!picker.value){state.textContent=followsChat?'follows chat':'';return;}
      state.textContent='checking…';
      try{const data=await api(base+'/models?'+query({provider:picker.value}));if(seq!==sequence)return;
        suggest(data.models);state.textContent=data.models.length?`${data.models.length} models`:'none listed; typed model is sent as-is';
        if(!modelInput.value)modelInput.value=providers.find(p=>p.id===picker.value)?.default_model??'';
      }catch(error){if(seq===sequence)state.textContent=error.message;}
    }
    picker.onchange=()=>{modelInput.value='';load();};
    const node=panel(title,field('provider',picker),field('model id',modelInput),models,toolbar(button('Check',load),state));
    load();return {node,picker,model:modelInput};
  }
  const settings=configuration.effective;
  const chat=route('Chat',settings.launch?.chat?.provider??'',settings.launch?.chat?.model??'');
  const dmn=route('DMN',settings.dmn.dmn_api_type??'',settings.dmn.use_chronpression?CHRONPRESSION:(settings.dmn.dmn_model??''),true,[CHRONPRESSION]);
  const reader=route('Reader',settings.reading.reader_api_type??'',settings.reading.reader_model??'',true);
  root.append(el('div',{class:'grid'},chat.node,dmn.node,reader.node));
  const request=()=>{const chron=dmn.model.value===CHRONPRESSION;return {provider:chat.picker.value,model:chat.model.value||null,
    dmn_provider:dmn.picker.value||null,dmn_model:chron?null:(dmn.model.value||null),chronpression:chron,
    reader_provider:reader.picker.value||null,reader_model:reader.model.value||null};};
  const start=button('Launch',async()=>{if(!chat.picker.value)throw new Error('Choose a chat provider');await operation(await api(base+'/launch',{method:'POST',body:request()}));notice('Launched · see Logs for running agents');},'primary');
  root.append(toolbar(start,button('Stop all',async()=>{await operation(await api('/api/stop-all',{method:'POST'}));},'danger')));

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
  const stopEmbed=button('Stop serving',()=>action('stop'));stopEmbed.disabled=!owned;
  root.append(panel('Embedding',
    el('div',{class:'grid'},field('provider',embedProvider),field('endpoint',endpoint),field('model id',model)),catalogue,
    el('div',{class:'two'},field('hf repo:quant',repo),field('launcher',executable)),
    toolbar(button('Models',()=>action('models')),button('Check',()=>action('check')),
      button('Save',async()=>{const current=await api(base+'/config');await api(base+'/config',{method:'PATCH',body:{revision:current.revision,patch:{embedding:readProfile()}}});notice('saved · restart running agents to apply');}),
      button('Serve',()=>action('start')),stopEmbed,embedState)));
}
