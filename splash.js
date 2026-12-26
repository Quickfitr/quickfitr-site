// If the app does not start within 12 seconds, take the start animation away.
setTimeout(function(){var s=document.getElementById('splash');if(s&&!s.dataset.handoff){s.classList.add('fade');setTimeout(function(){s.remove()},800)}},12000)
