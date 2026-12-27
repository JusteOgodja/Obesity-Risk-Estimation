"use strict";
const names = {all:"All features",lifestyle:"Lifestyle only",body_measurements:"Body measurements"};
const modelNames = {dummy:"Majority baseline",logistic:"Logistic regression",forest:"Random forest",gradient:"Gradient boosting"};
const labels = ["Insufficient", "Normal", "Overweight I", "Overweight II", "Obesity I", "Obesity II", "Obesity III"];
const percent = x => (100*x).toFixed(1)+"%";
const el = id => document.getElementById(id);
let report, track, model;
function make(tag, text, className){const e=document.createElement(tag);if(text!==undefined)e.textContent=text;if(className)e.className=className;return e}
function render(){
  const t=report.tracks[track], chosen=t.models.find(m=>m.model===t.selected), selected=t.models.find(m=>m.model===model);
  el("tracks").replaceChildren(...Object.keys(names).map(key=>{
    const b=make("button",names[key]);b.setAttribute("aria-pressed",String(key===track));b.onclick=()=>{track=key;model=report.tracks[key].selected;render()};return b;
  }));
  el("winner").textContent="CV pick: "+modelNames[chosen.model];
  el("models").replaceChildren(...t.models.map(m=>{
    const tr=make("tr",undefined,m.model===model?"active":"");const td=make("td"), button=make("button",modelNames[m.model]);button.setAttribute("aria-pressed",String(m.model===model));button.onclick=()=>{model=m.model;render()};td.append(button);tr.append(td,make("td",percent(m.cv_macro_f1)),make("td",percent(m.macro_f1)),make("td",percent(m.accuracy)));return tr;
  }));
  const imp=t.importance.slice(0,8), max=Math.max(.001,...imp.map(x=>Math.abs(x.mean)));
  el("importance").replaceChildren(...imp.map(x=>{
    const row=make("div",undefined,"barrow"), bartrack=make("div",undefined,"bartrack"), bar=make("div",undefined,"bar"+(x.mean<0?" negative":""));
    bar.style.width=(Math.abs(x.mean)/max*100)+"%";bartrack.append(bar);row.append(make("span",x.feature.replaceAll("_"," ")),bartrack,make("span",x.mean.toFixed(3)));return row;
  }));
  el("matrixsubtitle").textContent=modelNames[model]+" · test macro F1 "+percent(selected.macro_f1)+" · "+names[track];
  const head=make("thead"), hr=make("tr");hr.append(make("th","True / predicted"),...labels.map(l=>make("th",l)));head.append(hr);
  const high=Math.max(1,...selected.confusion.flat()), body=make("tbody");
  selected.confusion.forEach((row,i)=>{const tr=make("tr");tr.append(make("td",labels[i]));row.forEach((n,j)=>{const td=make("td",String(n));td.style.backgroundColor=n===0?"#f2f6f6":`rgba(8,127,121,${.13+.72*n/high})`;td.style.color=n/high>.65?"#fff":"#172638";td.setAttribute("title",labels[i]+" → "+labels[j]+": "+n);tr.append(td)});body.append(tr)});
  el("matrix").replaceChildren(head,body);
}
async function start(){
  try{
    const response=await fetch("results.json");if(!response.ok)throw new Error("Report unavailable");
    report=await response.json();if(report.schema_version!==1 || !report.tracks.all)throw new Error("Incompatible report");
    const d=report.dataset,s=report.split;
    el("summary").replaceChildren(...[[d.unique_rows.toLocaleString(),"Unique observations"],[s.test,"Holdout observations"],[report.labels.length,"Target labels"],[s.overlapping_groups,"Overlapping split groups"]].map(([num,label])=>{const card=make("div",undefined,"card");card.append(make("strong",String(num)),make("span",label));return card}));
    track="all";model=report.tracks[track].selected;render();el("status").hidden=true;el("dashboard").hidden=false;
  }catch(error){el("status").className="error";el("status").textContent="Unable to load the benchmark report. Start the local server from the repository instructions. "+error.message}
}
start();
