function panel24(stage)
% Supplement controls: independent continuation within each method, except
% the original 12-start screen, whose input is the TMM pre-update state.
stage=string(stage); p=config17;
trial=stage=="trial"; screen=stage=="screen"; curves=0:3; passes=1;
s1=["fixed1","fixed10","ctrl10","aa_half3","aa_half5","fp_half","fp_full","fp_aa3"];
s2=["secant","transfer","refined","quad","quad_fno"];
screened=["tmm","tangent","anchored"];
sites=[0 0;0 50;0 190;0 300;1 100;1 160;2 10;2 120;2 260;3 30;3 170;3 340];
seed=3701;
switch stage
    case "trial"
        routes=[s1,s2,screened,"rank","poly","full","half"]; curves=0;
    case "screen"
        routes=screened;
    case "extras"
        routes=[s2,s1];
    case "ranking"
        routes=["rank","poly","tmm"]; seed=6189;
    case "confirmation"
        routes=["refined","rank","tmm"]; seed=6312;
    case "subset"
        routes=["refined","rank","poly","secant","tmm"];
        seed=6312; curves=[0 2 3]; passes=2;
    case "original"
        routes=["tmm","transfer","secant","quad","quad_fno"];
    case "classical"
        routes=["half","full",s1];
    otherwise
        error('Unknown supplement protocol');
end
base=fullfile(p.root,'run07'); folder=fullfile(base,stage);
if ~isfolder(folder), mkdir(folder); end
if isfile(fullfile(folder,'complete.mat')), error('Already complete: %s',stage); end
if ~trial
    test=load(fullfile(base,'trial','complete.mat'));
    assert(strcmp(test.control,fileread(which('control24'))) && strcmp(test.panel,fileread(which('panel24'))));
    p.data=base;
    freeze16(p,"control",["control24","panel24","mix17","solve17","endpoint16","rtd_step","rtd_wave",...
        "rtd_current","rtd_density","rtd_device","features16","call16","network16","network17",...
        "config17","config16","transport_frame","frozen21","panels21"]);
end
meta=jsondecode(fileread(fullfile(p.original,'models','FNO_50','done.json')));
model=network17("FNO_50",false);
t=load(fullfile(p.original,'dataset.mat'),'st'); st=t.st;
stamp=struct('stage',stage,'seed',seed,'weights',meta.weights,'routes',routes,...
    'curves',curves,'passes',passes,'screen',screen,'sites',sites,'st',st);
manifest=char(fullfile(folder,'manifest.mat'));
if isfile(manifest), assert(isequaln(stamp,load(manifest))); else, save16(manifest,stamp); end
rng(seed,'twister'); M=table;
for rep=1:passes
    for c=curves
        d=rtd_device(p.ef(c+1)); zero=zeros(size(d.x));
        biases=0:10:350; if trial, biases=0:10:20; end
        if screen, biases=sites(sites(:,1)==c,2)'; end
        rtd_density(d,zero,0,2); call16(model,features16(d,zero,0,st),st);
        for method=routes(randperm(numel(routes)))
            history=[]; prev=zero; last=0;
            dest=fullfile(folder,"p"+rep,method);
            if ~isfolder(dest), mkdir(dest); end
            isScreen=screen || (trial && ismember(method,["anchored","tangent"]));
            isHalf=ismember(method,[s1,"half","full"]);
            group="aa"; if isHalf, group="half"; end
            R=table;
            for b=biases
                V=b/1000; name=sprintf('c%d_b%03d.mat',c,b);
                if isHalf
                    x=load(fullfile(p.original,'paths','coarse','TMM',"c"+c,sprintf('b%03d.mat',b)));
                    ref=x.a; ref.ok=ref.passed; ref.endpoint=x.endpoint;
                else
                    x=load(fullfile(p.root,'run02','mixed','core','TMM__aa_aitken__tmm',name));
                    ref=x.a;
                end
                assert(ref.ok && ref.V==V && x.job=="TMM");
                if isScreen
                    start=ref.start; history=[];
                else
                    start=prev-(V-last)*d.q*d.ramp;
                end
                path=char(fullfile(dest,name));
                if isfile(path) && ~trial
                    y=load(path);
                    assert(y.stage==stage && y.rep==rep && y.method==method && y.c==c && y.a.V==V);
                    assert(isequal(y.a.start,start) && strcmp(y.weights,meta.weights));
                    a=y.a; history=y.history;
                else
                    [a,history]=control24(d,V,start,method,model,st,history,isScreen);
                    save16(path,struct('stage',stage,'rep',rep,'method',method,'c',c,'a',a,...
                        'history',{history},'weights',meta.weights));
                end
                assert(a.updates<=201 && a.TMM>=0 && a.NN>=0 && a.fixed>=0);
                if isScreen, assert(a.TMM<=40); end
                if ismember(method,["half","full","aa_half3","aa_half5","secant","poly","tmm","quad"])
                    assert(a.NN==0);
                end
                if a.ok
                    assert(a.r<1e-6 && abs(a.net)<1e-5 && a.audit<1e-6 && abs(a.auditNet)<1e-5);
                    assert(a.endpoint.v(1)==0 && a.ef==d.E_f && a.endpoint.V==V);
                    assert(isequal(a.endpoint.v,a.U-a.U(1)));
                    if ismember(method,["fixed10","ctrl10"]), assert(a.NN==10); end
                    if method=="fixed1", assert(a.NN==1); end
                    if method=="tmm" || method=="half"
                        assert(norm(a.U-ref.U,inf)<1e-10);
                    end
                    if method=="rank" || method=="poly"
                        job="FNO_50"; if method=="poly", job="TMM"; end
                        h=load(fullfile(p.root,'run02','mixed','core',job+"__aa_aitken__"+method,name));
                        assert(norm(h.a.U-a.U,inf)<1e-10 && h.a.NN==a.NN && h.a.TMM==a.TMM);
                    end
                end
                r=table(rep,method,c,b,group,a.status,a.ok,a.updates,a.TMM,a.NN,a.fixed,a.fallback,...
                    a.inner_status,a.inner_updates,a.r,a.net,a.audit,a.auditNet,a.seconds,...
                    'VariableNames',{'pass','method','curve','mV','reference','status','ok','updates',...
                    'TMM','NN','fixed','fallback','inner_status','inner_updates','r','net','r3','net3','solve_s'});
                r.U_rel=NaN; r.left_err_eV=NaN; r.J_rel=NaN; r.J=NaN; r.current_ok=false;
                if a.ok
                    r.U_rel=norm(a.endpoint.v-ref.endpoint.v)/norm(ref.endpoint.v);
                    r.left_err_eV=abs(a.U(1)-ref.U(1))/d.ev;
                    r.J=a.endpoint.J; r.current_ok=a.endpoint.current_ok;
                    if b>0 && r.current_ok && ref.endpoint.current_ok, r.J_rel=abs(r.J/ref.endpoint.J-1); end
                    if ~isScreen, prev=a.U; last=V; end
                end
                R=[R;r]; %#ok<AGROW>
            end
            if trial, assert(all(R.ok) && all(R.current_ok),'Trial review required: %s',method); end
            M=[M;R]; %#ok<AGROW>
            writetable(M,fullfile(folder,'attempts.csv'));
            fprintf('%s %d c%d %s: %d/%d full=%d NN=%d fixed=%d\n',...
                stage,rep,c,method,nnz(R.ok),height(R),sum(R.TMM),sum(R.NN),sum(R.fixed));
        end
    end
end
expected=36*numel(curves); if screen, expected=height(sites); elseif trial, expected=3; end
assert(height(M)==expected*passes*numel(routes));
S=table;
for rep=1:passes
    for method=routes
        A=M(M.pass==rep & M.method==method,:);
        assert(height(A)==expected && height(unique(A(:,["curve","mV"])))==expected);
        B=A(A.ok,:);
        s=table(rep,method,expected,height(B),nnz(B.current_ok & B.mV>0),sum(A.TMM),sum(A.NN),sum(A.fixed),...
            nnz(A.fallback),nnz(A.inner_status=="pass"),nnz(A.inner_status=="budget"),...
            sum(A.solve_s),sum(B.solve_s),mean(B.U_rel),median(B.U_rel),mean(B.J_rel,'omitnan'),...
            'VariableNames',{'pass','method','attempts','accepted','Jpairs','TMM','NN','fixed','fallback',...
            'inner_pass','inner_budget','all_s','paired_s','U_mean','U_median','J_mean'});
        s.U_max=NaN; s.J_max=NaN;
        if ~isempty(B), s.U_max=max(B.U_rel); s.J_max=max(B.J_rel); end
        S=[S;s]; %#ok<AGROW>
    end
end
writetable(S,fullfile(folder,'summary.csv'));
save16(char(fullfile(folder,'complete.mat')),struct('stage',stage,'summary',S,'rows',M,'time',datetime('now'),...
    'control',fileread(which('control24')),'panel',fileread(which('panel24'))));
fprintf('PANEL_COMPLETE %s\n',stage);
end
