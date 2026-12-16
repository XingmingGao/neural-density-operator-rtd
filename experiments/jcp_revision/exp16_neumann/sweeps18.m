function sweeps18(kind,smoke)
% Fig. 8: continue own 1 nm forward endpoints. Fig. 9: transfer, no training.
% Fig. 10: adhere to the accelerated, rather than the half-step, protocol.
if nargin<2, smoke=false; end
p=config17; kind=string(kind);
assert(ismember(kind,["turn","grid","ood"]));
root=fullfile(p.root,'run03',kind);
if ~isfolder(root), mkdir(root); end
p.data=root;
freeze16(p,"sweep",["sweeps18","grid18","rtd_wave","rtd_density","rtd_current",...
    "rtd_step","rtd_device","build_stage2_refined_device","dznd_k","iterate16","solve17",...
    "features16","transport_frame","mix17","call16","network16","config16","endpoint16"]);
jobs=["TMM","FNO_50","C_50"]; curves=0;
if kind=="grid", jobs(end+1)="UNet_50"; curves=0:3; end
if kind=="ood", curves=0:5; end
if smoke
    path=fullfile(root,'trial');
    curves=0;
else
    path=fullfile(root,'full');
    assert(isfile(fullfile(root,'trial','complete.mat')),'Run smoke first');
end
if ~isfolder(path), mkdir(path); end
s=load(fullfile(p.original,'dataset.mat'),'st'); st=s.st;
M=table;
for job=jobs
    model=[]; proof=struct('st',st,'job',job,'kind',kind);
    if job~="TMM"
        proof.manifest=fileread(fullfile(p.original,'models',job,'done.json'));
        model=network16(job,false);
        if kind=="grid"
            proof.wrapper=fileread(fullfile(p.root,'nn18.py'));
            module=py.importlib.import_module('nn18');
            g=module.GridPredictor(char(job));
            z=rtd_device(p.ef(1)); u=[zeros(size(z.x)),-.02*z.ramp-.001];
            X=features16(z,u,.02,st);
            assert(isequal(call16(model,X,st),gridcall(g,X,st)),'Mismatch at training grid');
            model=g;
        end
    end
    checkpoint=char(fullfile(path,job+"_manifest.mat"));
    if isfile(checkpoint)
        assert(isequaln(load(checkpoint),proof),'Stale grid predictor or statistics');
    else
        save16(checkpoint,proof);
    end
    for c=curves
        d=rtd_device(p.ef(c+1));
        if kind=="grid", d=grid18(d.E_f); end
        wd=fullfile(path,job,"c"+c);
        if ~isfolder(wd), mkdir(wd); end
        if kind=="turn"
            full=table;
            for b=0:10:350
                a=anchor(p,job,c,b,"half",d);
                full=[full;row(d,job,c,b,"coarse_forward",a)]; %#ok<AGROW>
            end
            assert(a.ok,'Missing 350 mV turning state');
            list=340:-10:0;
            if smoke, list=list(1:2); end
            R=pathway(wd,"coarse_reverse",list,a,d,job,c,model,st,kind);
            left=anchor(p,job,c,260,"half",d);
            assert(left.ok,'Missing 260 mV entrance');
            list=261:330;
            if smoke, list=list(1:2); end
            [F,right]=pathway(wd,"fine_forward",list,left,d,job,c,model,st,kind);
            if right.ok
                G=pathway(wd,"fine_reverse",list(end)-1:-1:260,right,d,job,c,model,st,kind);
            else
                fprintf('REVIEW %s: turning state unavailable; no reverse sweep\n',job);
                G=table;
            end
            T=[full;R;F;G];
        elseif kind=="grid"
            list=0:10:350;
            if smoke, list=list(1:3); end
            T=pathway(wd,"grid",list,[],d,job,c,model,st,kind);
        else
            a=[];
            if c<=3
                a=anchor(p,job,c,350,"aa_aitken",d);
                assert(a.ok,'No valid 350 mV endpoint for accelerated continuation');
                list=360:10:450;
            else
                list=0:10:350;
            end
            if smoke, list=list(1:3); end
            T=pathway(wd,"ood",list,a,d,job,c,model,st,kind);
        end
        M=[M;T]; %#ok<AGROW>
        writetable(T,fullfile(wd,'points.csv'));
        fprintf('%s %s c%d: passed %d/%d current_ok %d\n',kind,job,c,nnz(T.ok),height(T),nnz(T.current_ok));
    end
end
writetable(M,fullfile(path,'points.csv'));
if ~smoke
    if kind=="grid", assert(height(M)==576); end
    if kind=="ood", assert(height(M)==336); end
    if kind=="turn" && height(M)~=3*(2*36+2*71)
        error('Review missing reverse scan. See retained endpoints and points.csv.');
    end
end
save16(char(fullfile(path,'complete.mat')),struct('kind',kind,'smoke',smoke,'time',datetime('now'),'M',M));
fprintf('SWEEP_COMPLETE %s smoke=%d\n',kind,smoke);
end

function a=anchor(p,job,c,b,rule,d)
if rule=="half"
    in=load(fullfile(p.original,'paths','coarse',job,"c"+c,sprintf('b%03d.mat',b)));
    a=in.a;
    a.ok=a.passed; a.endpoint=in.endpoint; a.seconds=in.ms/1000;
    a.n=a.ns(:,end); a.NN=a.calls*(job~="TMM"); a.TMM=a.calls-a.NN;
    a.start=a.us(:,1); a.ef=in.ef; a.from=in.from;
else
    method="pure"; if job=="TMM", method="tmm"; end
    in=load(fullfile(p.root,'run02','mixed','core',job+"__"+rule+"__"+method,sprintf('c%d_b%03d.mat',c,b)));
    a=in.a;
    assert(a.rule==rule && a.route==method);
end
assert(in.job==job && a.ef==d.E_f && a.V==b/1000);
end

function [T,a]=pathway(wd,part,list,entry,d,job,c,model,st,kind)
prev=zeros(size(d.x)); last=0; T=table;
if ~isempty(entry)
    assert(entry.ok);
    prev=entry.U; last=round(entry.V*1000);
    if kind=="turn", T=row(d,job,c,last,part,entry); end
end
for b=list
    V=b/1000;
    U=prev-(b-last)/1000*d.q*d.ramp;
    f=char(fullfile(wd,part+sprintf('_b%03d.mat',b)));
    if isfile(f)
        s=load(f); a=s.a;
        assert(s.job==job && a.ef==d.E_f && a.V==V && a.from==last && isequal(a.start,U));
    else
        if kind=="grid"
            predictor=[];
            if job~="TMM", predictor=@(u) gridcall(model,features16(d,u,V,st),st).'; end
            timer=tic;
            a=iterate16(d,V,U,.5,201,2,predictor);
            a.seconds=toc(timer); a.start=U; a.ef=d.E_f;
            a.ok=a.passed; a.n=a.ns(:,end);
            a.NN=a.calls*(job~="TMM"); a.TMM=a.calls-a.NN;
            a.endpoint=[];
            if a.ok, a.endpoint=endpoint16(d,a.U,V); end
        else
            method="pure"; if job=="TMM", method="tmm"; end
            rule="half"; if kind=="ood", rule="aa_aitken"; end
            a=solve17(d,V,U,rule,method,model,st,[]);
        end
        a.from=last;
        save16(f,struct('a',a,'job',job));
    end
    if a.ok, prev=a.U; last=b; end
    T=[T;row(d,job,c,b,part,a)]; %#ok<AGROW>
end
end

function T=row(d,job,c,b,part,a)
ok=a.ok; J=NaN; iok=false; gap=NaN; drop=NaN; left=NaN;
if ok
    assert(a.r<1e-6 && abs(a.net)<1e-5 && a.endpoint.v(1)==0);
    assert(isequal(a.endpoint.v,a.U-a.U(1)));
    if job=="TMM", assert(a.audit<1e-6 && abs(a.auditNet)<1e-5); end
    J=a.endpoint.J; iok=a.endpoint.current_ok;
    gap=a.endpoint.current_gap; left=a.U(1)/d.ev; drop=-a.endpoint.v(end)/d.ev;
end
T=table(job,c,d.E_f/d.ev,d.delta_x,part,b,a.from,a.status,ok,a.r,a.net,a.updates,a.TMM,a.NN,...
    a.seconds,J,iok,gap,left,drop,'VariableNames',{'job','curve','ef_eV','dx_nm','part','mV',...
    'previous_mV','status','ok','residual','net','updates','TMM','NN','seconds','J','current_ok',...
    'current_gap','left_eV','drop_V'});
end

function n=gridcall(model,X,st)
assert(size(X,2)==5 && all(X(:,1,1)==0));
z=double(model.raw(py.numpy.array(X)));
raw=expm1(reshape(z,size(X,1),size(X,3))*st.nstd+st.nmean)*st.nscale;
n=max(0,raw);
n(~isfinite(raw))=NaN;
end
