/* PawFund client-side inference — port 1:1 of the validated Python pipeline. */
let M = null;
const DEFAULTS = { state: 4, gender: 2, maturity: 2, fur: 1, dewormed: 1 };

fetch('model.json').then(r => r.json()).then(m => { M = m; initBreedSelect(); predict(); });

function initBreedSelect(){
  const sel = document.getElementById('breed');
  const entries = Object.entries(M.freq_maps['breed_f']).sort((a,b)=>b[1]-a[1]).slice(0,15);
  for (const kv of entries){ const o=document.createElement('option'); o.value=kv[0]; o.textContent=kv[0]; sel.appendChild(o); }
  const other=document.createElement('option'); other.value='__other'; other.textContent='Other / mixed'; sel.appendChild(other);
}

function buildFeatures(){
  const g = id => document.getElementById(id);
  const species = g('species').value === 'cat' ? 1 : 2;
  const ageMonths = Math.max(0, Math.min(255, Math.round(parseFloat(g('age').value||0)*12)));
  const health = 1 + parseInt(g('health').value);
  const vacc = g('vacc').checked ? 2 : 1;
  const ster  = g('ster').checked ? 2 : 1;
  const desc = g('desc').value || '';
  const words = desc.trim().split(/\s+/).filter(Boolean);
  const breedRaw = g('breed') && g('breed').options.length ? g('breed').value : 'Other';
  const row = {
    age_months: ageMonths, quantity: 1, fee: Math.log1p(Math.max(0, parseFloat(g('fee').value||0))),
    video_amt: 0, photo_amt: parseInt(g('photoamt').value||0),
    desc_len: desc.length, desc_words: words.length, desc_exc: (desc.match(/!/g)||[]).length,
    type: species, gender: DEFAULTS.gender, health, vaccinated: vacc, dewormed: DEFAULTS.dewormed,
    sterilized: ster, maturity: DEFAULTS.maturity, fur: DEFAULTS.fur, state: DEFAULTS.state,
    breed_f: (breedRaw === '__other') ? 'Other' : breedRaw, color_f: 'Black'
  };
  const v = [];
  M.num_cols.forEach((c,i)=> v.push((row[c]-M.mean[i]) / ((M.std[i]||0)||1)));
  M.cat_cols.forEach((c,ci)=>{ const val=row[c]; M.cat_values[ci].forEach(cat=> v.push(val===cat?1:0)); });
  M.freq_cols.forEach(c=> v.push(M.freq_maps[c][String(row[c])] || 0));
  return {row, v};
}

function rawPredict(v){
  let raw = M.baseline;
  for (const t of M.trees){
    let i = 0;
    while (t[i][0] >= 0){ const n=t[i]; i = (v[n[0]] <= n[1]) ? n[2] : n[3]; }
    raw += t[i][4];
  }
  return raw;
}

function predict(){
  if (!M) return;
  const b = buildFeatures(); const row = b.row;
  const p = 1/(1+Math.exp(-rawPredict(b.v)));
  const diff = 1-p;
  const tier = diff<0.35 ? ['easy','Fundable easily','b-easy'] : diff<0.65 ? ['mid','Needs some boost','b-mid'] : ['hard','Needs strong support','b-hard'];
  const months = {easy:2, mid:4, hard:6}[tier[0]];
  document.getElementById('cname').textContent = document.getElementById('pname').value || 'Your pet';
  const yrs = Math.round(row.age_months/12);
  document.getElementById('ctag').textContent = (row.type===1?'cat':'dog')+' · '+yrs+' yr'+(yrs===1?'':'s');
  document.getElementById('hero').textContent = row.type===1 ? '\u{1F431}' : '\u{1F436}';
  document.getElementById('pin').style.left = Math.round(diff*100)+'%';
  document.getElementById('diffnum').textContent = 'difficulty '+diff.toFixed(2);
  const badge = '<span class="badge '+tier[2]+'">'+tier[1]+'</span> ';
  document.getElementById('plantxt').innerHTML = badge + months+' monthly sponsors · RM15/mo each';
  const why=[];
  if (row.age_months<=24) why.push('\u2b50 young age boosts appeal');
  if (row.health===1 && row.type>0) why.push('\u2b50 healthy profile');
  if (row.vaccinated===2) why.push('\u2705 vaccinated (+trust)');
  if (row.photo_amt>=3) why.push('\u{1F4F8} '+row.photo_amt+' photos ready');
  if (diff>=0.65) why.push('\u26a0\uFE0F longer sponsor cycle suggested by model');
  document.getElementById('whytxt').textContent = why.join(' · ');
  const chips=document.getElementById('chips'); chips.innerHTML='';
  ['CV AUC 0.697','14,993 profiles','baseline 0.589','in-browser ML'].forEach(t=>{const s=document.createElement('span');s.className='chip';s.textContent=t;chips.appendChild(s);});
}

function openModal(){ document.getElementById('mname').textContent = document.getElementById('pname').value || 'your pet'; document.getElementById('modal').classList.add('open'); }
document.getElementById('modal').addEventListener('click', e=>{ if(e.target.id==='modal') e.target.classList.remove('open'); });
function fakePay(){ document.getElementById('paymsg').textContent = '\u2705 Simulated sponsorship confirmed (test mode). In production: Stripe Test Mode webhook -> shelter fund ledger.'; }
document.querySelectorAll('input,select,textarea').forEach(el=> el.addEventListener('change', predict));
