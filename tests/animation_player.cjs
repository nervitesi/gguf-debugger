// Exercise the exported player without a browser or third-party packages.
const fs = require('fs'), vm = require('vm'), assert = require('assert');
const html = fs.readFileSync(process.argv[2], 'utf8');
const encoded = html.match(/<div hidden data-role="data">([\s\S]*?)<\/div>/)[1];
const script = html.match(/<script>([\s\S]*?)<\/script>/)[1];
let scheduled, reduced = false, requests = 0, saved;
const strokes = [], dots = [];
const context = {
  setTransform(){}, clearRect(){strokes.length=0;dots.length=0;},
  beginPath(){this.points=[];}, moveTo(x,y){this.points.push([x,y]);}, lineTo(x,y){this.points.push([x,y]);},
  stroke(){strokes.push({color:this.strokeStyle,alpha:this.globalAlpha,width:this.lineWidth,points:this.points});},
  arc(x,y,r){assert(Number.isFinite(x+y+r));this.dot=[x,y,r];},
  fill(){dots.push({color:this.fillStyle,point:this.dot});}
};
class Element {
  constructor(){this.textContent='';this.children=[];this.style={};this.attributes={};this.value='';}
  append(...items){this.children.push(...items);}
  replaceChildren(){this.children=[];}
  setAttribute(k,v){this.attributes[k]=v;}
  animate(){return {cancel(){}};}
  getContext(){return context;}
  getBoundingClientRect(){return {width:736,height:400};}
  setPointerCapture(){}
}
const roles = [...html.matchAll(/data-role="([^"]+)"/g)].map(m=>m[1]);
const elements = Object.fromEntries(roles.map(role=>[role,new Element()]));
elements.data.textContent=encoded;elements.speed.value='750';
const root=new Element();
root.querySelector=selector=>elements[selector.match(/data-role="([^"]+)"/)[1]];
vm.runInNewContext(script,{
  document:{getElementById(){return root;},createElement(){return new Element();}},
  window:{devicePixelRatio:1,addEventListener(){},openai:{setWidgetState(state){saved=state;return Promise.resolve();}}},
  getComputedStyle(element){return {color:element.style.color?.includes('--orange') ? 'edit' : element.style.color?.includes('--blue') ? 'signal' : 'neutral'};},
  performance:{now(){return 100;}},
  matchMedia(){return {matches:reduced};},
  requestAnimationFrame(){requests++;return requests;},cancelAnimationFrame(){},
  setTimeout(fn){scheduled=fn;return 1;},clearTimeout(){scheduled=undefined;}
});
const seek=index=>elements.seek.oninput({target:{value:String(index)}});
const activeEdges=()=>strokes.filter(s=>s.width===2.2);
assert(elements.network.textContent.includes('2/3 tensori'));
assert(elements.network.textContent.includes('2 dipendenze'));
assert.equal(activeEdges().length,1); // Only the current tensor's recorded input.
assert.equal(requests,0); // No animation on initial appearance.
elements.next.onclick();
assert(elements.network.textContent.includes('3/3 tensori'));
assert.equal(activeEdges().length,1);
assert(requests>0);
elements.back.onclick();
assert(elements.network.textContent.includes('2/3 tensori')); // Rewinding removes future visits.
elements.edit.onclick();
assert(elements.event.textContent.startsWith('Modifica registrata'));
assert(elements.details.children.some(line=>line.textContent.includes('Esperti originali 5, 21')));
assert(elements.details.children.some(line=>line.textContent.includes('[0, 32)') && line.textContent.includes('[64, 96)')));
assert(activeEdges().every(s=>s.color==='edit'));
elements.back.onclick();
assert(activeEdges().every(s=>s.color==='signal')); // Rewinding removes future edits too.
seek(3);
assert(elements.network.textContent.startsWith('Epoca 2'));
assert(elements.network.textContent.includes('2/2 tensori'));
assert(elements.network.textContent.includes('1 dipendenze')); // Reused IDs never cross epochs.
assert.equal(activeEdges().length,1);
const before=JSON.stringify(dots.map(dot=>dot.point));
elements.rotation.oninput({target:{value:'80'}});
assert.notEqual(JSON.stringify(dots.map(dot=>dot.point)),before);
assert.equal(saved.privateContent.yaw,80*Math.PI/180);
assert.equal(saved.modelContent.graph_epoch,2);
reduced=true;
const prior=requests;seek(0);assert.equal(requests,prior);
seek(4);assert.equal(activeEdges().length,0); // Summary has no fabricated current operation.
seek(5);assert(elements.event.textContent.startsWith('Peso osservato dal vivo'));
assert(elements.details.children.some(line=>line.textContent.includes('fixture.weight')));
assert(elements.details.children.some(line=>line.style.display==='grid' && line.children.length===2));
assert(elements.details.children.some(line=>line.textContent.includes('Riferimento CPU con input q8_K')));
assert(elements.details.children.some(line=>line.textContent.includes('workspace privato')));
assert(elements.details.children.some(line=>line.textContent.includes('Peso dal GGUF originale verificato')));
seek(0);elements.weight.onclick();assert(elements.event.textContent.startsWith('Peso osservato dal vivo'));
elements.play.onclick();assert.equal(elements.play.textContent,'Pausa');
scheduled();assert(elements.position.textContent.startsWith('Evento 2 di'));
elements.play.onclick();assert.equal(elements.play.textContent,'Riproduci');
console.log('3D projection, actual edges, epoch isolation, rewind, edits, playback and reduced motion verified');
