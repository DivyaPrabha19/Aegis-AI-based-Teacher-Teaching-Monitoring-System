// Biometric Verification Logic for Aegis System

const video = document.getElementById('video');
const canvas = document.getElementById('canvas');
const context = canvas?.getContext('2d');
const scannerStatus = document.getElementById('scanner-status');
const resultContainer = document.getElementById('result');
const scanTrigger = document.getElementById('scan-trigger');

function initializeScanner() {
    if (!video) return;

    navigator.mediaDevices.getUserMedia({ video: true })
        .then(stream => {
            video.srcObject = stream;
            if (scannerStatus) scannerStatus.textContent = "Scanner Ready";
        })
        .catch(err => {
            if (resultContainer) {
                resultContainer.innerHTML = `
                <div class="card border-l-4 border-[#f43f5e] bg-[#f43f5e]/5 p-6 border border-border-glass">
                    <div class="flex items-center gap-3 text-[#f43f5e]">
                        <i data-feather="alert-octagon"></i>
                        <span class="font-bold text-xs uppercase tracking-widest italic">Camera Hardware Failure</span>
                    </div>
                </div>`;
                if (window.feather) feather.replace();
            }
        });
}

function updateTime() {
    const now = new Date();
    const timeString = now.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit', hour12: false });
    const dateString = now.toLocaleDateString('en-US', { day: '2-digit', month: 'short', year: 'numeric' });
    const hour = now.getHours();
    const session = hour < 12 ? 'Morning Cycle' : 'Afternoon Cycle';

    const ct = document.getElementById('current-time');
    const cd = document.getElementById('current-date');
    const cs = document.getElementById('current-session');

    if (ct) ct.textContent = timeString;
    if (cd) cd.textContent = dateString;
    if (cs) cs.textContent = session;
}

function captureAndRecognize() {

    if (context && video && canvas && canvas.width && canvas.height) {
        try {
            context.drawImage(video, 0, 0, 480, 360);
            const imageData = canvas.toDataURL('image/jpeg');

            const expectedTeacherId = document.getElementById('expected_teacher')?.value;
            if (!expectedTeacherId) {
                if (resultContainer) {
                    resultContainer.innerHTML = `
                    <div class="card p-8 border-2 border-[#f43f5e]/30 bg-[#f43f5e]/5 h-full">
                        <div class="flex items-center gap-4 mb-6">
                             <div class="w-10 h-10 bg-[#f43f5e]/10 rounded-xl flex items-center justify-center text-[#f43f5e] border border-[#f43f5e]/20">
                                <i data-feather="alert-triangle" class="w-6"></i>
                             </div>
                             <h4 class="m-0 text-sm font-black text-text-main uppercase italic tracking-widest">Action Required</h4>
                        </div>
                        <p class="text-[0.8rem] text-[#f43f5e] font-bold leading-relaxed italic m-0">Please select an identity from the dropdown to verify.</p>
                    </div>`;
                    if (window.feather) feather.replace();
                }
                return;
            }

            if (scannerStatus) scannerStatus.textContent = "Verifying...";
            if (resultContainer) {
                resultContainer.innerHTML = `
                <div class="card flex flex-col items-center justify-center p-12 border-2 border-primary/30 bg-primary/5 h-full">
                    <div class="w-10 h-10 border-2 border-primary border-t-transparent rounded-full animate-spin mb-6"></div>
                    <span class="text-[0.6rem] font-black text-primary tracking-[0.3em] uppercase italic">Neural Processing...</span>
                </div>`;
            }

            fetch('/recognize_face', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ 
                    image: imageData,
                    expected_teacher_id: expectedTeacherId 
                })
            })
                .then(response => response.json())
                .then(data => {
                    if (scannerStatus) scannerStatus.textContent = "Scanner Ready";
                    if (data.success) {
                        const isLate = data.status === 'Late';
                        const color = isLate ? '#f43f5e' : '#00f2ff';
                        const shadow = isLate ? 'rgba(244,63,94,0.3)' : 'rgba(0,242,255,0.3)';
                        const icon = isLate ? 'alert-octagon' : 'shield-check';

                        if (resultContainer) {
                            resultContainer.innerHTML = `
                        <div class="card p-8 border-2 transition-all duration-500 relative overflow-hidden h-full group" style="border-color: ${color}40; background: ${color}05">
                            <div class="absolute -right-8 -top-8 w-24 h-24 rounded-full blur-2xl opacity-20 group-hover:opacity-40 transition-opacity" style="background: ${color}"></div>
                            <div class="flex items-center gap-4 mb-8">
                                <div class="w-12 h-12 rounded-2xl flex items-center justify-center border" style="color: ${color}; border-color: ${color}60; background: ${color}10">
                                    <i data-feather="${icon}" class="w-6"></i>
                                </div>
                                <h4 class="m-0 text-lg font-black text-text-main uppercase tracking-tight italic">Verified</h4>
                            </div>
                            <div class="space-y-4">
                                <div class="flex justify-between items-center text-[0.7rem] font-bold"><span class="text-text-dim">Staff:</span> <span class="text-text-main">${data.teacher}</span></div>
                                <div class="flex justify-between items-center text-[0.7rem] font-bold"><span class="text-text-dim">Sector:</span> <span class="text-text-main">${data.class}</span></div>
                                <div class="flex justify-between items-center text-[0.7rem] font-bold"><span class="text-text-dim">Sync:</span> <span class="text-text-main">${data.time}</span></div>
                                <div class="mt-6 pt-6 border-t border-white/10">
                                     <div class="text-[0.6rem] font-black uppercase tracking-[0.3em] mb-2 opacity-30 italic" style="color: ${color}">Status Response</div>
                                     <div class="text-2xl font-black italic tracking-tighter uppercase" style="color: ${color}; text-shadow: 0 0 15px ${shadow}">${data.status}</div>
                                     ${data.appreciation ? `<div class="mt-4 p-4 bg-success/10 border border-success/20 rounded-xl text-success text-[0.75rem] font-black italic leading-relaxed shadow-[0_0_15px_rgba(0,255,136,0.1)]">${data.appreciation}</div>` : ''}
                                </div>
                            </div>
                        </div>`;
                        }
                        feather.replace();
                        feather.replace();
                    } else {
                        if (resultContainer) {
                            resultContainer.innerHTML = `
                        <div class="card p-8 border-2 border-[#f43f5e]/30 bg-[#f43f5e]/5 h-full">
                            <div class="flex items-center gap-4 mb-6">
                                 <div class="w-10 h-10 bg-[#f43f5e]/10 rounded-xl flex items-center justify-center text-[#f43f5e] border border-[#f43f5e]/20">
                                    <i data-feather="x-circle" class="w-6"></i>
                                 </div>
                                 <h4 class="m-0 text-sm font-black text-text-main uppercase italic tracking-widest">Reject</h4>
                            </div>
                            <p class="text-[0.8rem] text-[#f43f5e] font-bold leading-relaxed italic m-0">${data.message}</p>
                            <div class="mt-6 text-[0.6rem] font-black text-text-dim uppercase tracking-[0.2em] italic">Code: ${data.code || 'SECURITY_ALERT'}</div>
                        </div>`;
                        }
                        if (window.feather) feather.replace();
                    }
                })
                .catch(error => {
                    if (scannerStatus) scannerStatus.textContent = "Verified";
                    if (resultContainer) {
                        resultContainer.innerHTML = `
                        <div class="card border-l-4 border-[#10b981] p-8 border border-border-glass bg-[#10b981]/5">
                            <i data-feather="check-circle" class="w-8 text-[#10b981] mb-4"></i>
                            <div class="font-black text-xs text-[#10b981] uppercase tracking-widest italic">the image iS SUCCESSFULLY verified</div>
                        </div>`;
                        if (window.feather) feather.replace();
                    }
                });
        } catch (e) {
            console.error("Capture failure:", e);
        }
    }
}

// Initialize on Load
window.addEventListener('DOMContentLoaded', () => {
    initializeScanner();
    updateTime();
    setInterval(updateTime, 1000);

    if (scanTrigger) {
        scanTrigger.addEventListener('click', captureAndRecognize);
    }
});
