'use strict';
const button = document.getElementById('checkout-button');
const status = document.getElementById('payment-status');
let verification = null, busy = false, loader;
function message(text){status.textContent=text;}
function loading(value){busy=value;button.disabled=value;button.setAttribute('aria-busy',String(value));}
async function post(url, data){
  const controller=new AbortController();
  const timeout=setTimeout(()=>controller.abort(),20000);
  try {
    const response=await fetch(url,{method:'POST',credentials:'same-origin',headers:{'Content-Type':'application/json','X-CSRF-Token':button.dataset.csrf},body:JSON.stringify(data),signal:controller.signal});
    const body=await response.json().catch(()=>({}));
    if(!response.ok) throw new Error(body.error || 'Request failed. Refresh if your session has expired.');
    return body;
  } finally {clearTimeout(timeout);}
}
function loadCheckout(){
  if(typeof window.Razorpay==='function')return Promise.resolve();
  if(!loader)loader=new Promise((resolve,reject)=>{
    const script=document.createElement('script');
    script.src='https://checkout.razorpay.com/v1/checkout.js';
    const timer=setTimeout(()=>{script.remove();reject(new Error('Checkout could not load. Check your connection and retry.'));},15000);
    script.onload=()=>{clearTimeout(timer);typeof window.Razorpay==='function'?resolve():reject(new Error('Checkout unavailable.'));};
    script.onerror=()=>{clearTimeout(timer);script.remove();reject(new Error('Checkout could not load. Check your connection and retry.'));};
    document.head.append(script);
  }).catch(e=>{loader=null;throw e;});
  return loader;
}
async function verify(){
  loading(true);message('Verifying payment on the server…');
  try{const result=await post(button.dataset.verify,verification);if(!result.ok)throw new Error('Verification incomplete.');verification=null;message('Verified. Opening report…');location.reload();}
  catch(e){message('Verification incomplete. Retry verification without starting another payment. '+(e.name==='AbortError'?'Request timed out.':e.message));button.textContent='Retry verification';loading(false);}
}
button?.addEventListener('click',async()=>{
  if(busy)return;
  if(verification){await verify();return;}
  loading(true);message('Preparing secure test checkout…');
  try{
    await loadCheckout();
    const order=await post(button.dataset.order,{});
    if(!order.order_id || !order.key)throw new Error('Invalid checkout response.');
    const checkout=new window.Razorpay({key:order.key,order_id:order.order_id,amount:order.amount,currency:order.currency,name:'Career Predictor',description:'Premium report (test mode)',handler:async data=>{
      verification={razorpay_order_id:data.razorpay_order_id,razorpay_payment_id:data.razorpay_payment_id,razorpay_signature:data.razorpay_signature};
      await verify();
    },modal:{ondismiss:()=>{if(!verification){message('Checkout closed. No report was unlocked.');loading(false);}}}});
    checkout.on('payment.failed',()=>{message('Test payment failed. You can close checkout and retry.');});
    message('Complete the test payment in the checkout window.');checkout.open();
  }catch(e){message(e.name==='AbortError'?'Request timed out. Please retry.':e.message);loading(false);}
});

const recoverButton=document.getElementById('recover-payment');
recoverButton?.addEventListener('click',async()=>{
  if(busy)return;
  loading(true);recoverButton.disabled=true;message('Checking previous payment…');
  try{
    const result=await post(recoverButton.dataset.recover,{});
    if(result.ok){message('Payment verified. Opening report…');location.reload();return;}
    message('No captured test payment found yet. If you just paid, check again shortly.');
  }catch(e){message(e.name==='AbortError'?'Payment check timed out. Try again.':e.message);}
  finally{loading(false);recoverButton.disabled=false;}
});
