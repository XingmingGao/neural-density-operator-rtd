function generate16(mode)
arguments
    mode (1,1) string = "full"
end
p=config16; t=case_plan(p);
if mode=="smoke"
    d=rtd_device(.023953);
    u=zeros(size(d.x)); tt=tic;
    for b=[0 10 20]
        if b>0, u=u-.01*d.q*d.ramp; end
        a=iterate16(d,b/1000,u,.5,80,1,[]);
        assert(a.passed && a.audit<1e-6 && abs(a.auditNet)<1e-5);
        [v,l,r]=transport_frame(d,a.us,b/1000);
        assert(all(v(1,:)==0) && max(abs(l-r-d.q*b/1000))<1e-14);
        n=rtd_density(d,a.us(:,2),b/1000,1);
        assert(isequal(n,a.ns(:,2)));
        e=d; e.E_f=d.E_f+.001;
        n1=rtd_density(e,a.us(:,2)+.001,b/1000,1);
        assert(norm(n1-n)<1e-7*norm(n));
        fprintf('smoke: %d mV calls %d r %.3g q %.3g\n',b,a.calls,a.audit,a.auditNet);
        u=a.U;
    end
    fprintf('%d cases, %d added; %.2f s smoke\n',height(t),sum(t.extension),toc(tt));
    return
end
assert(mode=="full");
out=fullfile(p.data,'trajectories');
if ~isfolder(out), mkdir(out); end
plan=fullfile(p.data,'cases.csv');
if ~isfile(plan), writetable(t,plan); end
saved=readtable(plan,'TextType','string');
assert(isequaln(t(:,1:3),saved(:,1:3)));
freeze16(p,"generation",["config16","case_plan","generate16","iterate16","transport_frame",...
    "rtd_device","rtd_step","rtd_wave","rtd_density","rtd_current","build_stage2_refined_device",...
    "dznd_k","sequation","sequationrl"]);
levels=unique(t.id);
if isempty(gcp('nocreate')), parpool('Processes',p.workers); end
parfor j=1:numel(levels)
    curve(out,t(t.id==levels(j),:));
end
end

function curve(out,t)
ef=t.id(1)/1e6; d=rtd_device(ef);
folder=fullfile(out,sprintf('ef%06d',t.id(1)));
if ~isfolder(folder), mkdir(folder); end
prev=zeros(size(d.x)); last=0;
for i=1:height(t)
    b=t.mV(i); V=b/1000; file=fullfile(folder,sprintf('b%03d.mat',b));
    if isfile(file)
        rec=load(file); assert(rec.ef==ef && rec.b==b && rec.last==last && rec.group==t.split(i));
    else
        tic1=tic;
        pred=prev-(V-last)*d.q*d.ramp;
        tries={iterate16(d,V,pred,.5,80,1,[])};
        if ~safe(tries{1})
            tries{end+1}=iterate16(d,V,pred,.25,120,2,[]);
        end
        if ~safe(tries{end}) && V>last && V-last<=.050001
            % A separate continuation, never appended to a training pair.
            u=prev;
            for v=round(last*1000)+1:b
                p=u-.001*d.q*d.ramp;
                part=iterate16(d,v/1000,p,.5,60,1,[]);
                tries{end+1}=part; %#ok<AGROW>
                if ~safe(part), break; end
                u=part.U;
            end
        end
        pick=0;
        if tries{end}.V==V && safe(tries{end}), pick=numel(tries); end
        rec=struct('ef',ef,'b',b,'group',t.split(i),'last',last,'F0',d.F0,...
            'tries',{tries},'pick',pick,'seconds',toc(tic1));
        save16(file,rec);
    end
    if rec.pick>0
        prev=rec.tries{rec.pick}.U; last=V;
    end
    if rec.pick~=1 || mod(b,100)==0
        fprintf('ef=%.6f b=%d pick %d/%d first=%s shift %.3f meV %.2fs\n',...
            ef,b,rec.pick,numel(rec.tries),rec.tries{1}.status,rec.tries{1}.shift_meV,rec.seconds);
    end
end
end

function ok=safe(a)
% Keep large displacements for review, never relabel or silently replace.
ok=a.passed && (a.shift_meV<=50 || a.V==0);
end
