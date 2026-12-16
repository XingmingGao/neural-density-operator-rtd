function initial23(trial)
% Replay selection using only each method's own prior accepted states.
% TMM scores at losing candidates are post hoc and never enter the solve.
if nargin<1, trial=false; end
p=config17; root=fullfile(p.root,'run06'); reference=fullfile(root,'response','aa');
src=fullfile(p.data,'mixed','core'); assert(isfile(fullfile(src,'pass.mat')));
t=load(fullfile(p.original,'dataset.mat'),'st');
stamp=fullfile(root,'initial','trial','complete.mat');
mode="full"; curves=0:3; bias=0:10:350;
if trial
    mode="trial"; curves=0; bias=0:10:20;
else
    s=load(stamp); assert(strcmp(s.text,fileread(which('initial23'))));
    assert(isfile(fullfile(reference,'complete.mat')) && isfile(fullfile(root,'refine','aa','complete.mat')));
end
out=fullfile(root,'initial',mode); if ~isfolder(out), mkdir(out); end
if ~trial
    p.data=out;
    freeze16(p,"score",["initial23","solve17","features16","network17","network16","call16",...
        "rtd_step","rtd_device","rtd_density","rtd_wave","transport_frame","linear21"]);
end
A=table; M=table; S=table;
for job=["TMM","FNO_50","C_50"]
    if job=="TMM"
        routes=["tmm","poly"]; weights=""; model=[];
    else
        model=network17(job,false); routes=["rank","warm2","warm3","warm4","pure"];
        meta=jsondecode(fileread(fullfile(p.original,'models',job,'done.json')));
        weights=string(meta.weights);
    end
    for route=routes
        tag=job+"__aa_aitken__"+route;
        folder=fullfile(out,tag);
        if route=="rank" && ~isfolder(folder), mkdir(folder); end
        R=table;
        for c=curves
            d=rtd_device(p.ef(c+1)); H=[]; prev=zeros(size(d.x)); last=0;
            for b=bias
                V=b/1000; file=sprintf('c%d_b%03d.mat',c,b);
                f=load(fullfile(reference,file)); z=f.z;
                y=load(fullfile(src,tag,file)); a=y.a;
                assert(f.row.ok && f.ef==d.E_f && f.source=="aa");
                assert(a.route==route && a.V==V && a.rule=="aa_aitken" && y.job==job);
                assert(isequal(a.start,prev-(V-last)*d.q*d.ramp));
                if a.ok, prev=a.U; last=V; end
                switchU=a.switch_U;
                if route=="pure"
                    switchU=[]; if a.ok, switchU=a.U; end
                elseif startsWith(route,"warm") && ~isempty(switchU)
                    ns=find(a.trace(:,5)==1,1,'last');
                    target=10^(-str2double(extractAfter(route,"warm")));
                    assert(a.trace(ns,2)<target && all(a.trace(1:ns-1,2)>=target));
                    assert(a.trace(ns+1,5)==0 && isequal(switchU,a.states(:,ns+1)));
                end
                isRank=route=="rank";
                count=0; chosen=NaN; best=NaN; epsilon=NaN; regret=NaN;
                if isRank || route=="poly"
                    vs=a.start; deg=0;
                    if numel(H)>=2
                        vs(:,2)=2*H(end).U-H(end-1).U;
                        if numel(H)>=3, vs(:,3)=3*H(end).U-3*H(end-1).U+H(end-2).U; end
                        if numel(H)>=4, vs(:,4)=4*H(end).U-6*H(end-1).U+4*H(end-2).U-H(end-3).U; end
                        allow=all(isfinite(vs),1) & max(abs(vs-a.start),[],1)<.08*d.ev;
                        deg=find(allow)-1; vs=vs(:,allow);
                    end
                    take=size(vs,2);
                    if isRank && numel(H)>=2
                        count=take;
                        slope=H(end).defect-H(end-1).defect;
                        if numel(H)>2
                            lag=H(end-1).defect-H(end-2).defect;
                            slope=(slope.*lag>0).*sign(slope).*min(abs(slope),abs(lag));
                        end
                        n=call16(model,features16(d,vs,V,t.st),t.st).';
                        corrected=max(0,n+H(end).defect+slope);
                        neural=inf(count,1);
                        for k=1:count
                            if all(isfinite(corrected(:,k))) && max(corrected(:,k))>0 && max(corrected(:,k))<=1000*d.F0
                                [~,neural(k)]=rtd_step(d,vs(:,k),corrected(:,k),"N");
                            end
                        end
                        [~,take]=min(neural);
                        path=char(fullfile(folder,file));
                        if isfile(path) && ~trial
                            q=load(path);
                            assert(q.weights==weights && isequal(q.vs,vs) && isequal(q.neural,neural));
                            scores=q.scores;
                        else
                            scores=nan(count,1);
                            for k=1:count
                                density=rtd_density(d,vs(:,k),V,2);
                                [~,scores(k)]=rtd_step(d,vs(:,k),density,"N");
                            end
                            save16(path,struct('vs',vs,'weights',weights,'neural',neural,'scores',scores,'deg',deg));
                        end
                        [val,idx]=min(scores); best=deg(idx);
                        regret=scores(take)-val;
                        epsilon=norm(scores-neural,inf);
                        assert(all(isfinite(neural)) && regret<=2*epsilon+1e-12);
                        assert(abs(scores(take)-a.trace(1,2))<1e-12);
                        m=table(repmat(job,count,1),repmat(c,count,1),repmat(b,count,1),deg(:),...
                            neural,scores,(1:count)'==take,(1:count)'==idx,...
                            'VariableNames',{'job','curve','mV','degree','predicted','actual','selected','minimizer'});
                        M=[M;m]; %#ok<AGROW>
                    end
                    chosen=deg(take); assert(isequal(vs(:,take),switchU));
                    if isRank
                        assert(a.NN==count+a.ok);
                        if a.ok
                            defect=a.n-call16(model,features16(d,a.U,V,t.st),t.st).';
                            assert(isequal(y.history(end).defect,defect));
                        end
                    end
                    H=y.history;
                end
                r=table(job,route,c,b,a.ok,a.fallback,a.TMM,a.NN,count,chosen,best,regret,epsilon,...
                    z.slow_dim,z.rho,z.rho_gap,~isempty(switchU),...
                    'VariableNames',{'job','route','curve','mV','ok','fallback','TMM','NN','candidates',...
                    'choice','optimum','regret_V','epsilon_V','slow_dim','rho','threshold_gap','available'});
                r.err_norm=NaN; r.slow_norm=NaN; r.ratio=NaN; r.shape_rel=NaN;
                if r.available
                    e=switchU-f.U;
                    r.err_norm=norm(e); r.slow_norm=norm(z.P*e);
                    if r.err_norm>0, r.ratio=r.slow_norm/r.err_norm; end
                    r.shape_rel=norm(e-e(1))/norm(f.U-f.U(1));
                    if route=="tmm", assert(abs(f.row.init_slow-r.ratio)<1e-10 || norm(e)==0); end
                end
                R=[R;r]; %#ok<AGROW>
            end
        end
        A=[A;R]; %#ok<AGROW>
        ok=R.ok & R.available; t0=R.candidates>0;
        summary=table(job,route,height(R),nnz(ok),sum(R.TMM),sum(R.NN),sum(R.candidates),...
            nnz(t0),nnz(t0 & R.choice==R.optimum),mean(R.regret_V(t0)),mean(R.epsilon_V(t0)),...
            nnz(R.fallback),mean(R.ratio(ok),'omitnan'),median(R.ratio(ok),'omitnan'),...
            mean(R.slow_norm(ok)),mean(R.err_norm(ok)),mean(R.shape_rel(ok)),...
            'VariableNames',{'job','route','attempts','pairs','TMM','NN','candidate_calls',...
            'ranked_sites','minimum_selected','mean_regret','mean_score_gap','fallback','ratio_mean',...
            'ratio_median','slow_mean','err_mean','shape_mean'});
        S=[S;summary]; %#ok<AGROW>
        writetable(S,fullfile(out,'summary.csv')); writetable(A,fullfile(out,'details.csv'));
        if ~isempty(M), writetable(M,fullfile(out,'scores.csv')); end
        fprintf('%s %s pairs=%d mean projection=%.4g ranked=%d matches=%d\n',job,route,nnz(ok),...
            summary.ratio_mean,summary.ranked_sites,summary.minimum_selected);
    end
end
assert(height(A)==numel(curves)*numel(bias)*12 && sum(A.candidates)==height(M));
save16(char(fullfile(out,'complete.mat')),struct('text',fileread(which('initial23')),'time',datetime('now'),...
    'trial',trial,'details',A,'scores',M,'summary',S));
fprintf('INITIAL_CHECKED trial=%d\n',trial);
end
