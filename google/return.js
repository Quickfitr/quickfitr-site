// Google sends people back here with their sign-in in the part after "#", which no server ever sees. This page hands it on:
// in the browser to the start page (through this tab's storage), in the iPhone and Android app back into the app. See googleUrl() in src/lib/cloud.ts.
(function(){var back=location.hash.slice(1),app=/\.app$/.test(new URLSearchParams(back).get('state')||'')
history.replaceState(null,'',location.pathname)
if(!app){try{if(back)sessionStorage.setItem('quickfitr-google',back)}catch(e){}location.replace('/');return}
var to='com.quickfitr.app://login?'+back,a=document.getElementById('go'),t={de:'Weiter in der App',fr:'Continuer dans l’app',it:'Continua nell’app',es:'Seguir en la app',pt:'Continuar na app'}
a.textContent=t[(navigator.language||'').slice(0,2)]||'Continue in the app';a.href=to
location.href=to;setTimeout(function(){a.className='on'},900)})()
