function T=case380_17
% One matched entering state. The separate reference is never used for selection.
p=config17; d=rtd_device(p.ef(1)); V=.38;
out=fullfile(p.data,'case380'); if ~isfolder(out), mkdir(out); end
s=load(fullfile(p.original,'corrected','c0','b380.mat'));
assert(s.ok);
U=s.history{end}.U;
n=rtd_density(d,U,V,4);
[~,r,q]=rtd_step(d,U,n,"N");
ref=endpoint16(d,U,V);
assert(r<1e-6 && abs(q)<1e-5 && ref.current_ok);
fprintf('Independent reference: %.8g A/cm2, r=%.5g V, net=%.4g\n',ref.J,r,q);
save16(fullfile(out,'reference.mat'),struct('ref',ref,'r',r,'net',q));
orig=fullfile(p.original,'paths','coarse','TMM','c0');
a=load(fullfile(orig,'b370.mat')); b=load(fullfile(orig,'b380.mat'));
assert(a.a.passed && b.from==370 && isequal(a.a.U-.01*d.q*d.ramp,b.a.us(:,1)));
start=b.a.us(:,1); data=load(fullfile(p.original,'dataset.mat'),'st');
T=table;
for job=["TMM","FNO_50","C_50","FNO_1","C_1","FNO_2","C_2"]
    model=[]; if job~="TMM"
        model=network17(job,false);
        call16(model,features16(d,start,V,data.st),data.st);
    end
    for rule=["half","aa_aitken"]
        f=char(fullfile(out,job+"_"+rule+".mat"));
        if isfile(f)
            x=load(f); row=x.row; assert(isequal(x.a.start,start));
        else
            route="pure"; if job=="TMM", route="tmm"; end
            [a,~]=solve17(d,V,start,rule,route,model,data.st,[]);
            J=NaN; eV=NaN; eJ=NaN; gap=NaN; tmm_res=NaN; tmm_q=NaN;
            fin=[]; ok=false; cost=NaN; calls=NaN; after=NaN;
            if a.ok
                J=a.endpoint.J; eV=norm(a.endpoint.v-ref.v)/norm(ref.v);
                gap=abs(a.U(1)-U(1))/d.ev;
                if a.endpoint.current_ok, eJ=abs(J/ref.J-1); end
                [~,tmm_res,tmm_q]=rtd_step(d,a.U,rtd_density(d,a.U,V,3),"N");
                if job=="TMM", fin=a; else
                    [fin,~]=solve17(d,V,a.U,"aa_aitken","tmm",[],[],[]);
                end
                ok=fin.ok; cost=fin.seconds+a.seconds*(job~="TMM"); calls=fin.TMM;
                if ok, after=norm(fin.endpoint.v-ref.v)/norm(ref.v); end
            end
            row=table(job,rule,a.status,a.updates,a.seconds,J,eV,eJ,gap,tmm_res,tmm_q,ok,calls,cost,after,...
                'VariableNames',{'job','rule','status','updates','loop_s','J','v_rel','J_rel',...
                'left_gap_eV','TMM_residual_V','TMM_net','strict_ok','finish_TMM_calls','total_loop_s','after_v_rel'});
            save16(f,struct('row',row,'a',a,'fin',fin));
        end
        T=[T;row]; %#ok<AGROW>
        writetable(T,fullfile(out,'comparison.csv'));
        fprintf('%s %s: %s J %.7g eV %.4g eJ %.4g calls %.4g\n',job,rule,row.status,row.J,row.v_rel,row.J_rel,row.finish_TMM_calls);
    end
end
end
