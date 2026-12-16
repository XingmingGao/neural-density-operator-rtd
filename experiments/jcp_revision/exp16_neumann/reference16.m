function tableOut=reference16(p,j,smoke)
% Two explicitly specified alternative continuations. They do not replace the
% raw matched paths and are never used to choose a neural checkpoint.
d=rtd_device(p.ef(j));
[b,take]=schedule16(p,j,true);
switchAt=385-51*(j==5);
if smoke
    b=b(1:3); take=true(size(b));
end
folder=fullfile(p.data,'corrected',sprintf('c%d',j-1));
if smoke, folder=fullfile(folder,'trial'); end
if ~isfolder(folder), mkdir(folder); end
prev=zeros(size(d.x)); old=prev; last=0; A=[]; tableOut=table;
for k=1:numel(b)
    v=b(k); V=v/1000; f=fullfile(folder,sprintf('b%03d.mat',v));
    if isfile(f) && ~smoke
        rec=load(f);
        assert(rec.mV==v && rec.ef==d.E_f && rec.last==last && isequal(rec.start,prev));
    else
        start=tic; history={};
        if v<switchAt
            seed=prev-(v-last)/1000*d.q*d.ramp;
            if j==1 && v>=380
                factors=.1;
            else
                factors=[1 .5];
            end
            for w=factors
                z=rtd_solve(d,V,seed,"N",w,200,2);
                history{end+1}=z; %#ok<AGROW>
                if z.passed, break; end
            end
            method="continuation";
        else
            seed=2*prev-old;
            method="secant";
            if j==5 && v==334
                % Use the depleted double barrier ONLY to construct this guess.
                n=rtd_density(d,prev,last/1000,3);
                n(d.J1:d.J4)=0;
                u=prev-.001*d.q*d.ramp;
                seed=u-rtd_step(d,u,n,"N");
                method="restart";
            elseif j==5 && v==335
                seed=prev-.001*d.q*d.ramp;
            end
            radius=3; if j==5, radius=25; end
            z=local_root(d,V,seed,"N",A,radius);
            history={z}; A=z.A;
        end
        elapsed=toc(start);
        ok=z.passed; r4=NaN; q4=NaN; e=[];
        if ok && take(k)
            n4=rtd_density(d,z.U,V,4);
            [~,r4,q4]=rtd_step(d,z.U,n4,"N");
            e=endpoint16(d,z.U,V);
            ok=r4<1e-6 && abs(q4)<1e-5 && e.current_ok;
        end
        rec=struct('history',{history},'method',method,'ef',d.E_f,'mV',v,'last',last,...
            'ok',ok,'r4',r4,'q4',q4,'e',e,'start',prev,'seconds',elapsed,'A',A);
        save16(f,rec);
    end
    if ~rec.ok
        fprintf('CHECK continuation c%d halted at %d mV. No substitution.\n',j-1,v);
        break
    end
    A=rec.A; old=prev; prev=rec.history{end}.U; last=v;
    if take(k)
        row=table(j-1,v,rec.e.J,rec.r4,rec.q4,rec.method,rec.seconds,...
            'VariableNames',{'curve','mV','J','audit_V','net','method','solve_s'});
        tableOut=[tableOut;row]; %#ok<AGROW>
    end
    if mod(v,10)==0 || v==switchAt, fprintf('corrected c%d %d mV %s\n',j-1,v,rec.method); end
end
end
