function t=case_plan(p)
a=readtable(p.split,'TextType','string');
% The legacy header ef_eV actually stores energy in 10^-19 J.
e=round(a.ef_eV*1e6); b=round(a.bias_voltage_V*1000);
assert(numel(e)==1139 && size(unique([e b],'rows'),1)==1139);
t=table(e,b,a.split,false(size(b)),'VariableNames',{'id','mV','split','extension'});
levels=unique(e);
for i=1:numel(levels)
    for v=0:10:400
        if ~any(e==levels(i) & b==v)
            assert(v>300 && ismember(levels(i),[10000 15000 20000 25000 250000]));
            t(end+1,:)={levels(i),v,"train",true};
        end
    end
end
t=sortrows(t,{'id','mV'});
assert(height(t)==1189 && sum(t.extension)==50 && sum(t.split=="train")==847);
assert(sum(t.split=="validation")==171 && sum(t.split=="test")==171);
assert(isempty(intersect(levels,round(p.ef*1e6))));
t.ef_eV=t.id/(1e6*1.60218);
end
