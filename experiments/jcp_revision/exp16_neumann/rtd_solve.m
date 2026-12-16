function out=rtd_solve(d,V,U,bc,alpha,cap,level)
% Full update unless an explicit relaxation factor is passed.
if bc=="D"
    assert(abs(U(1))+abs(U(end)+d.q*V)<1e-11);
end
out=struct('V',V,'curve',d.curve,'dx',d.delta_x,'bc',bc,'alpha',alpha,...
    'avg',d.avg,'U0',U,'passed',false,'reason',"budget",'level',level);
track=nan(cap,7); best=inf;
for k=1:cap
    [n,nodes]=rtd_density(d,U,V,level);
    [du,r,q]=rtd_step(d,U,n,bc);
    score=r/1e-6;
    if bc=="N", score=max(score,abs(q)/1e-5); end
    track(k,:)=[k-1,r,q,U(1)/d.ev,U(end)/d.ev,min(U-U(1))/d.ev,nodes];
    if score<best
        best=score;
        out.U=U; out.n=n; out.r=r; out.net=q; out.bestIndex=k-1;
    end
    if score<1, break; end
    if k<cap, U=U-alpha*du; end
end
out.history=track(1:k,:); out.calls=k;
out.v=transport_frame(d,out.U,V);
out.drop=-out.v(end)/d.q;
assert(out.v(1)==0);
if best<1
    test=rtd_density(d,out.U,V,3);
    [dtest,out.check,out.checkNet]=rtd_step(d,out.U,test,bc);
    out.checkGap=norm(dtest-du,inf)/(2*d.q);
    out.passed=out.check<1e-6 && out.checkGap<1e-7 && (bc=="D" || abs(out.checkNet)<1e-5);
    out.reason="check";
    if out.passed, out.reason="pass"; end
else
    out.check=NaN; out.checkNet=NaN; out.checkGap=NaN;
end
end
