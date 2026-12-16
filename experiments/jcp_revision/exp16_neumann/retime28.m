function retime28(tag,r,dest)
% Repeat exactly one complete pass invalidated by an external load.
% Reuse the frozen full solver entry points, not their elapsed times.
tag=string(tag); dest=string(dest); p=config17;
assert(ismember(tag,["short","half"]) && ismember(r,1:3));
assert(~isfolder(dest) && maxNumCompThreads==1);
root=fullfile(p.root,'run08',tag);
original=load(fullfile(root,'full','complete.mat'));
test=load(fullfile(root,'trial','complete.mat'));
cfg=original.cfg; rule=cfg.rule;
assert(isequaln(cfg,test.cfg) && all(test.M.match) && all(original.M.match));
assert(cfg.tag==tag && rule=="half" && cfg.threads==1 && strcmp(cfg.release,version));
assert(strcmp(cfg.processor,getenv('PROCESSOR_IDENTIFIER')) && strcmp(cfg.python,p.py));
assert(isequal(cfg.nn,fileread(fullfile(p.root,'nn16.py'))));
for key=["timing26","config16","config17","features16","solve_path16","schedule16",...
        "iterate16","call16","network16","network17","solve17","mix17","control24",...
        "rtd_density","rtd_device","rtd_step","rtd_wave","rtd_current","transport_frame","endpoint16"]
    assert(isequal(cfg.(key),fileread(which(key))),'Source differs: %s',key);
end
t=load(fullfile(p.original,'dataset.mat'),'st'); st=t.st; assert(isequaln(st,cfg.st));
rng(cfg.seed,'twister'); models=struct;
for id=unique(cfg.methods(:,1),'stable')'
    if id=="TMM", models.TMM=[]; continue; end
    models.(id)=network17(id,false);
    meta=jsondecode(fileread(fullfile(p.original,'models',id,'done.json')));
    assert(meta.epochs==1500 && strcmp(meta.weights,cfg.weights.(id)));
end
assert(double(py.torch.get_num_threads())==1);
assert(strcmp(cfg.torch,char(py.getattr(py.importlib.import_module('torch'),'__version__'))));
M=original.M(original.M.pass==r,:); M.solve_s(:)=NaN;
grid=0:10:350; if tag=="short", grid=0:10:50; end
assert(height(M)==4*numel(grid)*size(cfg.methods,1));
mkdir(dest);
for c=0:3
    d=rtd_device(p.ef(c+1)); zero=zeros(size(d.x));
    rtd_density(d,zero,0,2);
    % Follow the recorded randomized order, including the network warm-up.
    order=unique(M(M.curve==c,["job","method"]),'stable');
    assert(height(order)==size(cfg.methods,1));
    for j=1:height(order)
        job=order.job(j); route=order.method(j); model=models.(job);
        arm=job+"__"+rule+"__"+route;
        prior=fullfile(root,'full',"p"+r,arm);
        folder=fullfile(dest,arm); mkdir(folder);
        isPath=ismember(route,["pure","tmm"]);
        if isPath
            clone=p; clone.data=folder; clone.bias{c+1}=grid;
            solve_path16(clone,c+1,false,job,model,st,false);
        else
            call16(model,features16(d,zero,0,st),st);
        end
        mask=M.curve==c & M.job==job & M.method==route;
        ix=find(mask); assert(isequal(M.mV(ix),grid'));
        prev=zero; last=0; history=[];
        for i=ix'
            b=M.mV(i); V=b/1000;
            if isPath
                rel=fullfile('paths','coarse',job,"c"+c,sprintf('b%03d.mat',b));
                s=load(fullfile(folder,rel)); base=load(fullfile(prior,rel));
                assert(s.from==base.from && s.job==job && base.job==job);
                a=s.a; ref=base.a; a.seconds=s.ms/1000;
                a.ok=a.passed; a.endpoint=s.endpoint; ref.endpoint=base.endpoint;
                a.TMM=a.calls*(job=="TMM"); a.NN=a.calls*(job~="TMM");
            else
                start=prev-(V-last)*d.q*d.ramp;
                name=sprintf('c%d_b%03d.mat',c,b);
                if startsWith(route,"fixed")
                    [a,history]=control24(d,V,start,route,model,st,history,false);
                else
                    [a,history]=solve17(d,V,start,rule,route,model,st,history);
                end
                save16(char(fullfile(folder,name)),struct('a',a,'history',{history},...
                    'rep',r,'job',job,'route',route));
                base=load(fullfile(prior,name),'a','rep','job','route'); ref=base.a;
                assert(base.rep==r && base.job==job && base.route==route && isequal(ref.start,start));
                if a.ok, prev=a.U; last=V; end
            end
            assert(a.V==V && ref.V==V && a.status==M.status(i) && a.ok==M.ok(i));
            assert(a.updates==M.updates(i) && a.TMM==M.TMM(i) && a.NN==M.NN(i));
            assert(norm(a.U-ref.U,inf)/d.ev<1e-9 && isfinite(a.seconds) && a.seconds>0);
            if a.ok
                assert(a.r<1e-6 && abs(a.net)<1e-5 && a.endpoint.v(1)==0);
                if route~="pure", assert(a.audit<1e-6 && abs(a.auditNet)<1e-5); end
                assert(a.endpoint.current_ok==ref.endpoint.current_ok && ...
                    (~a.endpoint.current_ok || abs(a.endpoint.J-ref.endpoint.J)<=1e-8*max(1,abs(ref.endpoint.J))));
            end
            M.solve_s(i)=a.seconds;
        end
        fprintf('%s %s p%d c%d %s %s verified %d\n',char(datetime('now')),tag,r,c,job,route,numel(ix));
    end
end
assert(all(isfinite(M.solve_s) & M.solve_s>0));
writetable(M,fullfile(dest,'attempts.csv'));
save16(char(fullfile(dest,'complete.mat')),struct('tag',tag,'rep',r,'M',M,'cfg',cfg,...
    'source',fileread(which('retime28')),'time',datetime('now')));
fprintf('RETIME_COMPLETE %s p%d rows=%d\n',tag,r,height(M));
end
